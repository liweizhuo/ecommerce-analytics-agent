"""只修正数据问题片段：已核实表格和分析原文不因局部失败被整体替换。"""

import asyncio
import copy
import json
import re
from dataclasses import dataclass

from answer_validation import prepare_validation, verify_answer
from assistant_reporting import compact, grounded_fallback
from evidence_bindings import resolve_short_ids, verify_bindings
from execution_limits import answer_repair_attempts

REPAIR_SYSTEM = """你是回答的数据编辑。只返回JSON {"replacements":[{"id":"片段ID","text":"修正片段"}]}。
只修改repair_items中的数据问题，其他原文由程序保留。分析角度、比较、推测不需要逐句对应字段；不要重写整篇或压缩成事实摘要。
数字、对象和引用必须来自当前evidence。若派生数字尚未实际计算，不猜结果；将该片段改为不带未经核算数值的定性表述，或省略该精确值。
表格片段仅返回对应单元格内容，不增加行/列。不能证明原因时可保留合理假设并标明可能性，不以此删除分析。"""


@dataclass
class AnswerRepair:
    answer: str
    issues: list
    edits: list
    repair_attempts: int = 0
    repair_error: str | None = None

    def metadata(self):
        return {
            "mode": "partial_data_repair" if self.issues else "validated_analysis",
            "issues": self.issues,
            "edits": self.edits,
            "repair_attempts": self.repair_attempts,
            "repair_error": self.repair_error,
        }


def normalize_references(answer):
    def references(match):
        return "".join("[" + ref + "]" for ref in re.findall(r"T\d+", match.group(1)))

    answer = re.sub(r"[（(【](T\d+(?:[、,， ]+T\d+)*)[）)】]", references, answer)
    return re.sub(r"\[(T\d+(?:[、,， ]+T\d+)+)\]", references, answer)


def answer_parts(answer):
    parts = []
    lines = answer.splitlines(keepends=True)
    for index, line in enumerate(lines):
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        if body.lstrip().startswith("|"):
            structural = bool(re.fullmatch(r"[\s|:-]+", body)) or (
                index + 1 < len(lines) and bool(re.fullmatch(r"[\s|:-]+", lines[index + 1].strip()))
            )
            for piece in re.split(r"(?<!\\)(\|)", body):
                parts.append(
                    {
                        "text": piece,
                        "kind": "literal" if piece == "|" or not piece.strip() else "cell",
                        "structural": structural,
                    }
                )
        else:
            for piece in re.findall(r"[^。；;，]+[。；;，]?|[。；;，]", body):
                parts.append({"text": piece, "kind": "text", "structural": piece.lstrip().startswith("#")})
        if ending:
            parts.append({"text": ending, "kind": "literal", "structural": True})
    for index, part in enumerate(parts):
        part["id"] = "part:" + str(index)
    return parts


def check_part(text, evidence, question, prepared):
    # Enumeration markers are layout, not business statistics.
    content = re.sub(r"^\s*(?:[-*]\s+|\d+[.)、]\s+)", "", text)
    return verify_answer(content, evidence, question, prepared=prepared)


def inspect_answer(answer, evidence, question=""):
    prepared = prepare_validation(evidence, question)
    normalized = normalize_references(answer)
    try:
        normalized = resolve_short_ids(normalized, prepared[0])
    except ValueError:
        pass  # Individual parts below report ambiguous or unknown identifiers.
    parts = answer_parts(normalized)
    issues = []
    for part in parts:
        if part["kind"] == "literal" or not part["text"].strip():
            continue
        try:
            check_part(part["text"], evidence, question, prepared)
        except ValueError as exc:
            issues.append({"id": part["id"], "text": part["text"], "kind": part["kind"], "error": str(exc)})
    # A cell alone has no entity identity. Validate the row before editing its cells.
    header = ""
    line_parts = []
    for part in parts + [{"text": "\n", "kind": "literal"}]:
        if "\n" not in part["text"]:
            line_parts.append(part)
            continue
        line = "".join(item["text"] for item in line_parts)
        if line.lstrip().startswith("|"):
            cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
            from evidence_bindings import METRICS

            if any(cell in METRICS for cell in cells):
                header = line
        else:
            header = ""
        contextual = header + "\n" + line if header and header != line else line
        try:
            verify_bindings(contextual, evidence)
        except ValueError as exc:
            for item in line_parts:
                if item.get("structural") or item["kind"] == "literal" or not re.search(r"\d", item["text"]):
                    continue
                item["binding_context"] = contextual
                if not any(issue["id"] == item["id"] for issue in issues):
                    issues.append({"id": item["id"], "text": item["text"], "kind": item["kind"], "error": str(exc)})
        line_parts = []
    return parts, issues, prepared


def finish_repair(parts, issues, prepared, evidence, question, replacements=None):
    parts = copy.deepcopy(parts)
    replacements = replacements or {}
    bad = {item["id"] for item in issues}
    edits = []
    substantive = False
    for part in parts:
        if part["id"] in bad:
            replacement = replacements.get(part["id"], "")
            if replacement:
                try:
                    check_part(replacement, evidence, question, prepared)
                    if part.get("binding_context"):
                        verify_bindings(part["binding_context"].replace(part["text"], replacement, 1), evidence)
                    if "\n" in replacement or part["kind"] == "cell" and "|" in replacement:
                        raise ValueError("单元格修正不能改变表格结构")
                except ValueError:
                    replacement = ""
            if not replacement:
                replacement = "需核对" if part["kind"] == "cell" else ""
            edits.append({"id": part["id"], "original": part["text"], "replacement": replacement})
            part["text"] = replacement
        if not part["structural"] and part["kind"] != "literal" and part["text"] != "需核对":
            words = re.sub(r"\[T\d+\]|[\s#*|。；;:-]", "", part["text"])
            substantive = substantive or bool(words)
    text = "".join(part["text"] for part in parts).strip()
    if issues:
        text = re.sub(r"，(?=\s*(?:\n|$))", "。", text)
    if not substantive:
        text = grounded_fallback(evidence, question)
        try:
            verify_answer(text, evidence, question, prepared=prepared)
        except ValueError:
            text = "本轮已取得数据，请查看数据依据。" + "".join("[" + ref + "]" for ref in evidence)
    # A single current source is unambiguous; never append all sources to an uncited draft.
    if not issues and len(evidence) == 1 and not re.search(r"\[T\d+\]", text) and re.search(r"\d", text):
        text += "[" + next(iter(evidence)) + "]"
    return AnswerRepair(text, issues, edits)


def repair_answer_locally(answer, evidence, question=""):
    if not evidence:
        return AnswerRepair(grounded_fallback({}, question), [], [])
    parts, issues, prepared = inspect_answer(answer, evidence, question)
    return finish_repair(parts, issues, prepared, evidence, question)


def request_patch(client, messages, job):
    # StopIteration cannot be transferred through an asyncio Future; turn an exhausted
    # response iterator into an ordinary recoverable error before leaving the worker thread.
    try:
        return client.call(messages, job, "answer_repair", None)
    except (StopIteration, StopAsyncIteration) as exc:
        raise ValueError("局部修正未获得有效响应") from exc


async def repair_answer(answer, evidence, question, client=None, job=None):
    if not evidence:
        return repair_answer_locally(answer, evidence, question)
    parts, issues, prepared = inspect_answer(answer, evidence, question)
    replacements = {}
    attempts = 0
    error = None
    if issues and client is not None:
        for _ in range(answer_repair_attempts()):
            attempts += 1
            try:
                context = {
                    "question": question,
                    "original_answer": answer,
                    "repair_items": issues,
                    "evidence": {key: compact(value) for key, value in evidence.items()},
                }
                message = (
                    await asyncio.to_thread(
                        request_patch,
                        client,
                        [
                            {"role": "system", "content": REPAIR_SYSTEM},
                            {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))},
                        ],
                        job,
                    )
                )["choices"][0]["message"]
                payload = json.loads(message.get("content") or "")
                allowed = {item["id"] for item in issues}
                for item in payload.get("replacements", []):
                    if isinstance(item, dict) and item.get("id") in allowed and isinstance(item.get("text"), str):
                        replacements[item["id"]] = normalize_references(item["text"])
                break
            except Exception as exc:
                error = type(exc).__name__
                break
    result = finish_repair(parts, issues, prepared, evidence, question, replacements)
    result.repair_attempts = attempts
    result.repair_error = error
    return result

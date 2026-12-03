/** Static frontend gate: parse actual JS and reject the old function-replacement architecture. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "acorn";

const root = fileURLToPath(new URL("../", import.meta.url));

export function checkFrontend(directory = path.join(root, "app/studio_web")) {
  const html = fs.readFileSync(path.join(directory, "index.html"), "utf8");
  const source = fs.readFileSync(path.join(directory, "studio.js"), "utf8");
  const tree = parse(source, { ecmaVersion: "latest", sourceType: "script" });
  const functions = new Set();
  for (const node of tree.body) {
    if (node.type !== "FunctionDeclaration") continue;
    if (functions.has(node.id.name)) throw Error(`Duplicate frontend function: ${node.id.name}`);
    functions.add(node.id.name);
  }
  for (const node of tree.body) {
    const expression = node.type === "ExpressionStatement" ? node.expression : null;
    if (
      expression?.type === "AssignmentExpression" &&
      expression.left.type === "Identifier" &&
      functions.has(expression.left.name)
    ) {
      throw Error(`Function replacement chain remains: ${expression.left.name}`);
    }
  }
  if (/originalConversation|当前是界面预览|不执行真实查询|布局占位/.test(source + html))
    throw Error("Demo execution remains");
  if (/new MutationObserver|createElement\(["']style["']\)/.test(source))
    throw Error("Runtime DOM/style patching remains");
  if (!html.includes("/assets/studio.js") || !html.includes("/assets/studio.css"))
    throw Error("Missing separated assets");
  return { passed: true, functions: functions.size, files: 3, duplicateFunctions: 0, runtimeFunctionReplacements: 0 };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  console.log(JSON.stringify(checkFrontend(process.argv[2] ? path.resolve(process.argv[2]) : undefined)));
}

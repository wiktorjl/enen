"use strict";

const C_KEYWORDS = new Set([
  "break", "case", "const", "continue", "default", "do", "else", "enum",
  "extern", "for", "goto", "if", "register", "return", "sizeof", "static",
  "struct", "switch", "typedef", "union", "volatile", "while",
]);
const C_TYPES = new Set([
  "char", "double", "float", "int", "long", "short", "signed", "unsigned",
  "void", "size_t", "uint32_t", "Net", "Config", "ClassificationMetrics",
]);

function appendSourceToken(fragment, text, className = "") {
  if (!text) return;
  if (!className) {
    fragment.append(document.createTextNode(text));
    return;
  }
  const span = document.createElement("span");
  span.className = className;
  span.textContent = text;
  fragment.append(span);
}

function highlightCSource(source) {
  const fragment = document.createDocumentFragment();
  let index = 0;
  let lineStart = true;
  while (index < source.length) {
    if (lineStart) {
      const directive = source.slice(index).match(/^[ \t]*#[^\n]*(?:\n|$)/);
      if (directive) {
        appendSourceToken(fragment, directive[0], "tok-preprocessor");
        index += directive[0].length;
        lineStart = true;
        continue;
      }
    }
    if (source.startsWith("//", index)) {
      const end = source.indexOf("\n", index);
      const stop = end < 0 ? source.length : end + 1;
      appendSourceToken(fragment, source.slice(index, stop), "tok-comment");
      index = stop;
      lineStart = true;
      continue;
    }
    if (source.startsWith("/*", index)) {
      const end = source.indexOf("*/", index + 2);
      const stop = end < 0 ? source.length : end + 2;
      const token = source.slice(index, stop);
      appendSourceToken(fragment, token, "tok-comment");
      index = stop;
      lineStart = token.endsWith("\n");
      continue;
    }
    const character = source[index];
    if (character === '"' || character === "'") {
      const quote = character;
      let stop = index + 1;
      while (stop < source.length) {
        if (source[stop] === "\\") stop += 2;
        else if (source[stop++] === quote) break;
      }
      appendSourceToken(fragment, source.slice(index, stop), "tok-string");
      index = stop;
      lineStart = false;
      continue;
    }
    const identifier = source.slice(index).match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (identifier) {
      const word = identifier[0];
      const className = C_KEYWORDS.has(word)
        ? "tok-keyword"
        : C_TYPES.has(word) ? "tok-type" : "";
      appendSourceToken(fragment, word, className);
      index += word.length;
      lineStart = false;
      continue;
    }
    const number = source.slice(index).match(
      /^(?:0[xX][0-9A-Fa-f]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[uUlLfF]*/,
    );
    if (number) {
      appendSourceToken(fragment, number[0], "tok-number");
      index += number[0].length;
      lineStart = false;
      continue;
    }
    appendSourceToken(fragment, character);
    index += 1;
    lineStart = character === "\n";
  }
  return fragment;
}

"""Prompt files, tool-response rendering and output parsing (docs/design-decisions.md, 1-4)."""

import json
import re
from pathlib import Path

PROMPTS = Path(__file__).parent / "prompts"

MAX_SEARCHES = 6
TOP_K = 8
MAX_PARAGRAPH_WORDS = 200

NO_RESULTS = "No results."
INVALID_CALL = "Error: invalid search call."
LIMIT_REACHED = "Search limit reached. Give your final answer now."

TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
# Qwen3.5's native tool-call format, as its chat template and the tinker-cookbook qwen3_5 renderer
# write it: <tool_call>\n<function=search>\n<parameter=query>\n...\n</parameter>\n</function>\n</tool_call>
XML_CALL = re.compile(r"^\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*$", re.DOTALL)
XML_PARAM = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
CITE = re.compile(r"<cite>(.*?)</cite>", re.DOTALL)


def load_seed_prompt():
    return (PROMPTS / "seed.txt").read_text(encoding="utf-8").strip()


def load_search_tool():
    return json.loads((PROMPTS / "search_tool.json").read_text(encoding="utf-8"))


def truncate(text, max_words=MAX_PARAGRAPH_WORDS):
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " …"


def render_results(hits, seen):
    """Tool-response text for one search. Adds newly shown doc_ids to `seen`."""
    if not hits:
        return NO_RESULTS
    blocks = []
    for hit in hits:
        if hit["doc_id"] in seen:
            blocks.append(f"[{hit['doc_id']}] {hit['title']} (shown above)")
        else:
            blocks.append(f"[{hit['doc_id']}] {hit['title']}\n{truncate(hit['text'])}")
            seen.add(hit["doc_id"])
    return "\n\n".join(blocks)


def _parse_xml_call(body):
    """(name, arguments) of a Qwen3.5 XML tool call, or None if malformed (the renderer's rules)."""
    match = XML_CALL.match(body)
    if not match:
        return None
    args, pos = {}, 0
    for param in XML_PARAM.finditer(match.group(2)):
        if match.group(2)[pos:param.start()].strip():
            return None
        args[param.group(1).strip()] = param.group(2).strip("\n")
        pos = param.end()
    if match.group(2)[pos:].strip():
        return None
    return match.group(1).strip(), args


def parse_tool_calls(text):
    """One entry per <tool_call> in an assistant turn: the search query, or None if invalid.

    Reads Qwen3's JSON calls and Qwen3.5's XML calls. An unterminated <tool_call> (generation cut
    off) counts as an invalid call.
    """
    queries = []
    for body in TOOL_CALL.findall(text):
        if "<function=" in body:
            call = _parse_xml_call(body)
            query = call[1].get("query") if call and call[0] == "search" else None
            queries.append(query.strip() if isinstance(query, str) and query.strip() else None)
            continue
        try:
            call = json.loads(body)
            args = call["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            query = args["query"] if call["name"] == "search" else None
        except (json.JSONDecodeError, KeyError, TypeError):
            query = None
        queries.append(query.strip() if isinstance(query, str) and query.strip() else None)
    return queries


def parse_final(text):
    """(answer, cited doc_ids) from the final assistant turn; the last tags count."""
    answers = ANSWER.findall(text)
    cites = CITE.findall(text)
    if not answers:
        return "", []
    ids = re.split(r"[,\s]+", cites[-1]) if cites else []
    cited = [i.strip("[]") for i in ids if i.strip("[]")]
    return answers[-1].strip(), list(dict.fromkeys(cited))

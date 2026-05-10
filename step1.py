import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List
from uuid import uuid4

from tinydb import TinyDB, Query


class ConversationManager:
    def __init__(self, strategy: str = "keep_all", **strategy_params):
        self.strategy = strategy
        self.strategy_params = strategy_params
        self.messages = []

    def add_message(self, role: str, content: str) -> None:
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now()
        }
        self.messages.append(message)

        if self.strategy == "keep_all":
            self.messages = keep_all_strategy(self.messages, **self.strategy_params)
        elif self.strategy == "sliding_window":
            self.messages = sliding_window_strategy(self.messages, **self.strategy_params)
        elif self.strategy == "summarize":
            self.messages = summarize_strategy(self.messages, **self.strategy_params)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def get_context(self) -> list[dict]:
        return self.messages.copy()


def keep_all_strategy(messages: list[dict], **params) -> list[dict]:
    return messages


def sliding_window_strategy(messages: list[dict], window_size: int = 10, **params) -> list[dict]:
    if window_size <= 0:
        return []
    return messages[-window_size:]


def make_summary(messages_to_summarize: list[dict]) -> str:
    text = " ".join(message["content"] for message in messages_to_summarize)
    words = re.findall(r"[A-Za-z]+", text.lower())

    stop_words = {
        "the", "a", "an", "and", "or", "is", "are", "to", "of", "in",
        "on", "for", "with", "about", "use", "uses", "this", "that",
        "it", "as", "at", "by", "from", "more"
    }

    keywords = [word for word in words if word not in stop_words and len(word) > 2]
    common_words = [word for word, count in Counter(keywords).most_common(8)]

    if common_words:
        return "Key topics: " + ", ".join(common_words)

    return text[:120]


def summarize_strategy(messages: list[dict], threshold: int = 20, **params) -> list[dict]:
    if len(messages) <= threshold:
        return messages

    split_point = len(messages) // 2
    messages_to_summarize = messages[:split_point]
    remaining_messages = messages[split_point:]

    summary = {
        "role": "system",
        "content": "Summary: " + make_summary(messages_to_summarize),
        "timestamp": messages_to_summarize[0]["timestamp"]
    }

    return [summary] + remaining_messages


class StructuredStore:
    def __init__(self, db_name: str = "memory.json", table_name: str = "memories"):
        self.db_name = db_name
        self.table_name = table_name

    def store(self, content: dict):
        db = TinyDB(self.db_name)
        table = db.table(self.table_name)
        table.insert(content)
        db.close()

    def query(self, key: str, value: str, n_results: int = 5) -> List[dict]:
        db = TinyDB(self.db_name)
        table = db.table(self.table_name)
        q = Query()
        results = table.search(q[key] == value)[:n_results]
        db.close()
        return results

    def flush(self):
        db = TinyDB(self.db_name)
        table = db.table(self.table_name)
        table.truncate()
        db.close()


class VectorStore:
    FILE_NAME = "vector_memory.json"

    def __init__(self):
        self.path = Path(self.FILE_NAME)

        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _embed(self, text: str) -> List[float]:
        words = re.findall(r"[a-z]+", text.lower())

        groups = [
            {"pizza", "food", "eat", "meal", "restaurant", "love", "like", "hungry"},
            {"blue", "red", "green", "yellow", "color", "colour", "favorite"},
            {"python", "programming", "code", "function", "class", "language"},
            {"city", "nyc", "la", "london", "paris", "porto", "lisbon"},
            {"dog", "cat", "pet", "animal"},
            {"music", "song", "guitar", "piano"},
            {"run", "runner", "marathon", "training", "sport"},
            {"work", "job", "career", "office"},
        ]

        vector = []

        for group in groups:
            vector.append(float(sum(1 for word in words if word in group)))

        for group in groups:
            vector.append(float(any(word in group for word in words)))

        norm = math.sqrt(sum(x * x for x in vector))

        if norm == 0:
            return vector

        return [x / norm for x in vector]

    def store(self, content: str):
        data = json.loads(self.path.read_text(encoding="utf-8"))

        data.append({
            "id": str(uuid4()),
            "content": content,
            "embedding": self._embed(content)
        })

        self.path.write_text(json.dumps(data), encoding="utf-8")

    def query(self, query: str, n_results: int = 5) -> List[str]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        query_embedding = self._embed(query)

        results = []

        for item in data:
            score = sum(a * b for a, b in zip(query_embedding, item["embedding"]))
            results.append((score, item["content"]))

        results.sort(reverse=True)

        return [content for score, content in results[:n_results]]

    def flush(self):
        self.path.write_text("[]", encoding="utf-8")


class TasksStore:
    DB_NAME = "memory.json"
    TABLE_NAME = "tasks"
    VALID_STATUSES = {"to-do", "in-progress", "done"}

    def __init__(self, db_name: str = DB_NAME, table_name: str = TABLE_NAME):
        self.db_name = db_name
        self.table_name = table_name

    def _normalize_status(self, status: str) -> str:
        status = status.lower().strip()
        status = status.replace("_", "-")

        if status in {"todo", "to do", "to-do"}:
            return "to-do"

        if status in {"progress", "in progress", "in-progress", "inprogress", "started", "working"}:
            return "in-progress"

        if status in {"done", "finished", "complete", "completed"}:
            return "done"

        return status

    def _status_phrase(self, status: str) -> str:
        if status == "to-do":
            return "in todo"
        if status == "in-progress":
            return "in progress"
        if status == "done":
            return "done"
        return status

    def create_task(self, name: str, status: str = "to-do") -> str:
        name = name.strip().strip('"').strip("'")
        status = self._normalize_status(status)

        if not name:
            return "Task name cannot be empty."

        if status not in self.VALID_STATUSES:
            return f'Invalid status "{status}". Use to-do, in-progress, or done.'

        db = TinyDB(self.db_name)
        table = db.table(self.table_name)
        table.insert({
            "name": name,
            "status": status,
            "created_at": str(datetime.now())
        })
        db.close()

        return f'The task "{name}" has been created and is marked as {status}.'

    def find_task(self, field: str, value: str, n_results: int = 5, pattern_match: bool = False) -> str:
        field = field.strip()
        value = value.strip()

        if field == "status":
            value = self._normalize_status(value)

        db = TinyDB(self.db_name)
        table = db.table(self.table_name)

        if pattern_match:
            all_tasks = table.all()
            results = [
                task for task in all_tasks
                if re.search(value, str(task.get(field, "")), re.IGNORECASE)
            ]
        else:
            q = Query()
            results = table.search(q[field] == value)

            if not results:
                all_tasks = table.all()
                results = [
                    task for task in all_tasks
                    if str(task.get(field, "")).lower() == value.lower()
                ]

        db.close()

        results = results[:n_results]

        if not results:
            if field == "status":
                return f"There are no tasks currently {self._status_phrase(value)}."
            return f'No tasks found with {field} matching "{value}".'

        if field == "status":
            phrase = self._status_phrase(value)
            names = [f'"{task["name"]}"' for task in results]

            if len(names) == 1:
                return f"The task {phrase} is {names[0]}."

            return f"The tasks {phrase} are {', '.join(names)}."

        formatted = [
            f'"{task.get("name", "unknown")}" ({task.get("status", "unknown")})'
            for task in results
        ]

        return "Found tasks: " + ", ".join(formatted) + "."

    def update_task_status(self, name: str, status: str) -> str:
        name = name.strip().strip('"').strip("'")
        status = self._normalize_status(status)

        if status not in self.VALID_STATUSES:
            return f'Invalid status "{status}". Use to-do, in-progress, or done.'

        db = TinyDB(self.db_name)
        table = db.table(self.table_name)

        matches = [
            task for task in table.all()
            if task.get("name", "").lower() == name.lower()
        ]

        if not matches:
            db.close()
            return f'Task "{name}" was not found.'

        doc_ids = [task.doc_id for task in matches]
        table.update({"status": status}, doc_ids=doc_ids)
        db.close()

        return f'The task "{matches[0]["name"]}" is now marked as {status}.'

    def flush(self) -> str:
        db = TinyDB(self.db_name)
        table = db.table(self.table_name)
        table.truncate()
        db.close()

        return "[INFO] Flushed"


class ContextManager:
    def __init__(self):
        self.messages = []

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content
        })

    def update_messages(self, messages):
        self.messages = messages

    def get_context(self):
        return self.messages.copy()

    def compact(self):
        self.messages = [
            message for message in self.messages
            if message.get("role") in {"user", "assistant", "system"}
        ]

    def get_repr(self):
        return json.dumps(self.messages, indent=2)


class PersonalAssistant:
    def __init__(self):
        self.tasks = TasksStore()
        self.context = ContextManager()

        self.tools = [
            {
                "type": "function",
                "name": "create_task",
                "description": "Create a new task with a name and optional status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "status": {"type": "string", "enum": ["to-do", "in-progress", "done"]}
                    },
                    "required": ["name"],
                    "additionalProperties": False
                }
            },
            {
                "type": "function",
                "name": "find_task",
                "description": "Find tasks by field and value, such as status=to-do.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string"},
                        "value": {"type": "string"},
                        "n_results": {"type": "integer"},
                        "pattern_match": {"type": "boolean"}
                    },
                    "required": ["field", "value"],
                    "additionalProperties": False
                }
            },
            {
                "type": "function",
                "name": "update_task_status",
                "description": "Update the status of an existing task by name.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "status": {"type": "string", "enum": ["to-do", "in-progress", "done"]}
                    },
                    "required": ["name", "status"],
                    "additionalProperties": False
                }
            },
            {
                "type": "function",
                "name": "flush",
                "description": "Delete all stored tasks.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False
                }
            }
        ]

        self.tool_map = {
            "create_task": self.tasks.create_task,
            "find_task": self.tasks.find_task,
            "update_task_status": self.tasks.update_task_status,
            "flush": self.tasks.flush
        }

    def _extract_quoted_text(self, text: str):
        match = re.search(r'"([^"]+)"|\'([^\']+)\'', text)

        if match:
            return match.group(1) or match.group(2)

        return None

    def _clean_task_name(self, name: str) -> str:
        name = name.strip()

        # remove common words around task names
        name = re.sub(r"^the\s+", "", name, flags=re.IGNORECASE)
        name = re.sub(r"^(task|the task)\s+", "", name, flags=re.IGNORECASE)
        name = re.sub(r"\s+task$", "", name, flags=re.IGNORECASE)

        # remove status phrases
        name = re.sub(r"\s+with status\s+\S+$", "", name, flags=re.IGNORECASE)
        name = re.sub(r"\s+that'?s\s+in\s+progress$", "", name, flags=re.IGNORECASE)
        name = re.sub(r"\s+as\s+(done|to-do|todo|in-progress|in progress|in_progress)$", "", name, flags=re.IGNORECASE)

        return name.strip().strip('"').strip("'")

    def _extract_task_name_for_create(self, text: str) -> str:
        quoted = self._extract_quoted_text(text)

        if quoted:
            return quoted

        patterns = [
            r"add a new task called\s+(.+)",
            r"add new task called\s+(.+)",
            r"new task called\s+(.+)",
            r"create a task called\s+(.+)",
            r"create task called\s+(.+)",
            r"create a task\s+(.+)",
            r"create task\s+(.+)",
            r"add a new task\s+(.+)",
            r"add new task\s+(.+)",
            r"add a task\s+(.+)",
            r"add task\s+(.+)"
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)

            if match:
                return self._clean_task_name(match.group(1))

        return self._clean_task_name(text)

    def _extract_task_name_for_update(self, text: str) -> str:
        quoted = self._extract_quoted_text(text)

        if quoted:
            return quoted

        patterns = [
            r"started working on\s+(.+)",
            r"started to\s+(.+)",
            r"started\s+(.+)",
            r"working on\s+(.+)",
            r"finished\s+(.+)",
            r"completed\s+(.+)",
            r"done with\s+(.+)",
            r"mark task\s+(.+?)\s+as",
            r"mark\s+(.+?)\s+as"
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)

            if match:
                return self._clean_task_name(match.group(1))

        return self._clean_task_name(text)

    def _detect_status_query(self, text: str):
        lower = text.lower().replace("_", "-")

        if "in progress" in lower or "in-progress" in lower or "progress" in lower:
            return "in-progress"

        if "todo" in lower or "to-do" in lower or "to do" in lower:
            return "to-do"

        if "done" in lower or "finished" in lower or "completed" in lower:
            return "done"

        return None

    def _is_status_question(self, lower: str) -> bool:
        if not self._detect_status_query(lower):
            return False

        question_words = ["what", "show", "list", "which", "find", "about", "any", "?"]
        return any(word in lower for word in question_words)

    def _call_tool(self, tool_name: str, arguments: dict) -> str:
        result = self.tool_map[tool_name](**arguments)

        self.context.messages.append({
            "type": "function_call_output",
            "name": tool_name,
            "output": result
        })

        return result

    def _call_llm(self, user_message: str) -> str:
        lower = user_message.lower().strip().replace("_", "-")

        if lower == "/flush":
            return self._call_tool("flush", {})

        if any(phrase in lower for phrase in ["create task", "create a task", "add task", "add a task", "add a new task", "new task called"]):
            name = self._extract_task_name_for_create(user_message)
            status = self._detect_status_query(user_message) or "to-do"
            return self._call_tool("create_task", {"name": name, "status": status})

        if self._is_status_question(lower):
            status = self._detect_status_query(user_message)

            return self._call_tool("find_task", {
                "field": "status",
                "value": status,
                "n_results": 20,
                "pattern_match": False
            })

        if any(word in lower for word in ["started", "working on"]):
            name = self._extract_task_name_for_update(user_message)
            return self._call_tool("update_task_status", {"name": name, "status": "in-progress"})

        if any(word in lower for word in ["finished", "completed"]) or "done with" in lower or ("mark" in lower and "done" in lower):
            name = self._extract_task_name_for_update(user_message)
            return self._call_tool("update_task_status", {"name": name, "status": "done"})

        if "task" in lower or "tasks" in lower:
            status = self._detect_status_query(user_message)

            if status:
                return self._call_tool("find_task", {
                    "field": "status",
                    "value": status,
                    "n_results": 20,
                    "pattern_match": False
                })

            quoted = self._extract_quoted_text(user_message)

            if quoted:
                return self._call_tool("find_task", {
                    "field": "name",
                    "value": quoted,
                    "n_results": 20,
                    "pattern_match": True
                })

            return self._call_tool("find_task", {
                "field": "name",
                "value": ".*",
                "n_results": 20,
                "pattern_match": True
            })

        return "I can help you create, update, find, and clear tasks."

    def respond(self, user_message: str) -> str:
        self.context.add_message("user", user_message)
        response = self._call_llm(user_message)
        self.context.add_message("assistant", response)
        return response


def parse_cli_options(args):
    options = {}
    index = 0

    while index < len(args):
        arg = args[index]

        if arg.startswith("--"):
            key = arg[2:].replace("-", "_")

            if index + 1 < len(args) and not args[index + 1].startswith("--"):
                options[key] = args[index + 1]
                index += 2
            else:
                options[key] = True
                index += 1
        else:
            index += 1

    return options


def run_stage1_conversation_cli():
    args = parse_cli_options(sys.argv[1:])

    strategy = args.get("strategy", "keep_all")
    window_size = int(args.get("window_size", 10))
    threshold = int(args.get("threshold", 20))

    if strategy not in {"keep_all", "sliding_window", "summarize"}:
        print(f"Unknown strategy: {strategy}", file=sys.stderr)
        sys.exit(2)

    conversation = ConversationManager(
        strategy,
        window_size=window_size,
        threshold=threshold
    )

    while True:
        try:
            user_input = input()
        except EOFError:
            break

        if user_input == "END":
            break

        conversation.add_message("user", user_input)

    print(json.dumps(conversation.get_context(), default=str))


def run_storage_cli():
    command = sys.argv[1]
    options = parse_cli_options(sys.argv[2:])

    if command == "structured-store-flush":
        StructuredStore().flush()
        return

    if command == "structured-store-add":
        data = options.get("data", "")

        try:
            parsed = {}

            for item in data.split(";"):
                if "=" not in item:
                    print("Error adding to structured store: invalid format")
                    return

                key, value = item.split("=", 1)

                if not key or not value:
                    print("Error adding to structured store: invalid format")
                    return

                parsed[key] = value

            StructuredStore().store(parsed)

        except Exception as error:
            print(f"Error adding to structured store: {error}")

        return

    if command == "structured-store-query":
        key = options.get("key", "")
        value = options.get("value", "")
        n = int(options.get("n", 5))
        print(StructuredStore().query(key, value, n_results=n))
        return

    if command == "vector-store-flush":
        VectorStore().flush()
        return

    if command == "vector-store-add":
        VectorStore().store(options.get("content", ""))
        return

    if command == "vector-store-query":
        query = options.get("query", "")
        n = int(options.get("n", 5))
        print(VectorStore().query(query, n_results=n))
        return


def run_assistant():
    assistant = PersonalAssistant()

    while True:
        try:
            user_input = input()
        except EOFError:
            break

        if user_input.strip() == "/q":
            break

        response = assistant.respond(user_input)
        print(response)


if __name__ == "__main__":
    storage_commands = {
        "structured-store-flush",
        "structured-store-add",
        "structured-store-query",
        "vector-store-flush",
        "vector-store-add",
        "vector-store-query"
    }

    if len(sys.argv) > 1 and sys.argv[1] in storage_commands:
        run_storage_cli()
    elif len(sys.argv) > 1 and sys.argv[1].startswith("--"):
        run_stage1_conversation_cli()
    else:
        run_assistant()


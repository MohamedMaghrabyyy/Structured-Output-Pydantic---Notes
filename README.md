# Structured-Output-Pydantic---Notes
My notes on the Structured output and Pydantic courses on deeplearning.ai

# Structured Output

Dealing with free-form text in a chat session is relatively easy because we, as humans, can understand and extract the information we need from natural language.

However, when integrating LLMs into software engineering applications, extracting information from free-form text becomes much more difficult.

One approach is to write parsers (using regex, for example), but this can become very complicated. We might get unpredictable outputs, miss edge cases, and struggle to handle different branches in the expected output structure. This makes the solution difficult to maintain and scale.

Instead, we want the LLM to return structured data, such as JSON, so that we can easily validate and consume it in our code.

There are three common approaches:

## 1. Proprietary Structured Output APIs

LLM providers offer built-in structured output capabilities through their APIs.

For example, OpenAI provides Structured Outputs, which allows us to define a JSON Schema that the model's response must follow. It also supports function/tool calling, where we can define the expected structure of tool arguments.

**Pros:**
- We get structured, predictable output that is easy to consume in code.
- Schema enforcement reduces parsing errors.
- Easy to integrate into applications.
- Schemas can evolve as the application requirements change.

**Cons:**
- Depending on the model and task, structured output constraints can sometimes affect generation quality.
- Provider-specific implementations can introduce vendor lock-in.
- Switching providers may require significant refactoring if the application depends heavily on proprietary APIs.

## 2. Reprompting

Libraries such as Instructor and LangChain can enforce user-defined schemas and validators on the model's response.

The library validates the generated output. If validation fails, it sends the validation errors back to the model and asks it to correct the response.

This process can be repeated until the output passes validation or the retry limit is reached.

**Pros:**
- Can work with different LLM providers.
- Offers flexibility in defining the output structure.
- Supports additional validation rules, such as regex for date formats, valid email addresses, and other field constraints.
- Can handle validation requirements beyond basic JSON syntax.

**Cons:**
- Retries increase latency and API costs.
- The model might fail to produce a valid response even after multiple retries.
- Validation and retry logic add complexity to the application.

## 3. Structured Generation (Constrained Decoding)

Libraries such as Outlines use constrained decoding to control the model's token generation process.

Instead of generating arbitrary tokens and validating the result afterward, constrained decoding works at the token level during generation.

It uses constraints (such as a JSON Schema or regular expression) to prevent the model from selecting tokens that would produce invalid output. This is achieved by masking the logits of tokens that violate the constraints before sampling the next token.

**Pros:**
- Prevents invalid output at the generation level rather than relying on retries.
- Can provide highly reliable structured generation.
- Can be lightweight, depending on the implementation.
- Can be combined with smaller, self-hosted models to improve structured generation.

**Cons:**
- Generally requires access to the model's decoding process and logits.
- This makes it particularly suitable for self-hosted and open-weight models.
- Usually cannot be applied directly to closed-source APIs that don't expose the necessary generation controls.

## 1. JSON Schema

**JSON Schema** is a standard for defining and validating the structure and constraints of JSON data.

It specifies what fields an object should contain, their data types, which fields are required, and additional constraints such as minimum values or string formats.

**Example:**

Suppose we want a JSON object representing a user:

```json
{
  "name": "Ahmed",
  "age": 24,
  "email": "ahmed@example.com"
}
```

We can define its JSON Schema as follows:

```json
{
  "type": "object",
  "properties": {
    "name": {
      "type": "string"
    },
    "age": {
      "type": "integer",
      "minimum": 0
    },
    "email": {
      "type": "string",
      "format": "email"
    }
  },
  "required": ["name", "age", "email"],
  "additionalProperties": false
}
```

This schema ensures that:
- `name` must be a string.
- `age` must be a non-negative integer.
- `email` must be a string with an email format.
- All three fields are required.
- No additional fields are allowed.

**Note:** JSON Schema defines the expected structure; it doesn't automatically validate anything. A validator or an API implementing schema enforcement must apply it.

---

## 2. Pydantic

**Pydantic** is a Python library for data validation and parsing using Python type annotations.

Instead of manually defining validation rules or writing parsers, you define Python classes with typed fields, and Pydantic handles validating incoming data against those definitions.

It can also generate JSON Schema from your models.

**Example:**

```python
from pydantic import BaseModel, Field, EmailStr

class User(BaseModel):
    name: str
    age: int = Field(ge=0)
    email: EmailStr

# Parse and validate incoming data
user = User(
    name="Ahmed",
    age=24,
    email="ahmed@example.com"
)

print(user.name)
print(user.model_dump())
```

If we try passing an invalid age or email, Pydantic raises a `ValidationError`.

We can also generate a JSON Schema from the model:

```python
schema = User.model_json_schema()
print(schema)
```

### How they relate to structured output

- **JSON Schema:** Defines the expected JSON structure and constraints.
- **Pydantic:** Defines data models in Python and validates data against them. It can also generate JSON Schema.
- **LLM structured output:** We can use a Pydantic model to define the desired output, convert it into JSON Schema, and pass that schema to an LLM provider or a library such as Instructor.

In other words, Pydantic makes it convenient to define and validate structured data in Python, while JSON Schema provides a standardized way to describe that structure across different systems.

# OpenAI Structured Output & Tools Notes

## JSON Mode
- Turned on with a **field**: `response_format={"type": "json_object"}`
- You **also** need to mention "JSON" in the messages (usually the system prompt), otherwise the API errors.
- Guarantees **valid JSON only**. It doesn't guarantee your keys, types, or nesting.
- Basically legacy now. Use it only when the output shape is dynamic or the model doesn't support Structured Outputs.

```python
resp = client.chat.completions.create(
    model="...",
    response_format={"type": "json_object"},
    messages=[
        {"role": "system", "content": "Respond in JSON with keys: origin, destination, date."},
        {"role": "user", "content": "Cairo to Hurghada on Jan 20"},
    ],
)
data = json.loads(resp.choices[0].message.content)
```

## Structured Outputs (JSON Schema)
- `response_format={"type": "json_schema", "json_schema": {...}}`
- With `strict: True` the output **always matches the schema** (constrained decoding: invalid tokens are masked during generation).

```python
response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "flight_info",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "flight_number": {"type": "string"},
                "seats_left": {"type": "integer"},
                "cabin": {"type": "string", "enum": ["economy", "business", "first"]}
            },
            "required": ["flight_number", "seats_left", "cabin"],
            "additionalProperties": False
        }
    }
}
```

### Strict mode rules
- Root must be an **object**.
- **Every** property must be in `required`.
- `additionalProperties: false` on every object.
- Optional field = still required, but nullable: `{"type": ["string", "null"]}`
- Some JSON Schema keywords are not supported in strict mode.

### What strict guarantees

| | `strict: false` / JSON mode | `strict: true` |
|---|---|---|
| Invent extra fields | Possible | Impossible |
| Skip fields | Possible | Impossible |
| Wrong types | Possible | Impossible |
| Values outside `enum` | Possible | Impossible |
| **Wrong values** (made-up IDs) | Possible | **Still possible** |

→ Strict guarantees the **shape**, not the **truth**. Still validate values yourself.
→ If the model refuses, you get `message.refusal` instead of JSON.

### Reusable types (`$defs` + `$ref`)
```json
{
  "type": "object",
  "properties": {
    "lead_passenger": {"$ref": "#/$defs/person"},
    "other_passengers": {"type": "array", "items": {"$ref": "#/$defs/person"}},
    "emergency_contact": {"anyOf": [{"$ref": "#/$defs/person"}, {"type": "null"}]}
  },
  "required": ["lead_passenger", "other_passengers", "emergency_contact"],
  "additionalProperties": false,
  "$defs": {
    "person": {
      "type": "object",
      "properties": {
        "first_name": {"type": "string"},
        "age": {"type": "integer"}
      },
      "required": ["first_name", "age"],
      "additionalProperties": false
    }
  }
}
```
- `#` = root of the schema → `#/$defs/person`
- Recursion works (a `$ref` to `person` inside `person`).
- Nullable `$ref` → use `anyOf` with `null`.

### `response_format` and Pydantic
- `.create()` → takes a **JSON schema dict only**.
- The raw HTTP API only ever receives JSON. Pydantic is a Python-side convenience.

## Tools (Function Calling)
- `tools` = a list. Each entry is an envelope (`type`, `name`, `description`); the **JSON schema goes in `parameters`**.
- The model sees the name, description, and parameter descriptions, so they're part of the prompt.

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_reservation_details",
            "description": "Get full details of a reservation by its ID.",
            "parameters": {
                "type": "object",
                "properties": {"reservation_id": {"type": "string"}},
                "required": ["reservation_id"],
                "additionalProperties": False
            },
            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_reservation",
            "description": "Cancel a reservation. Only call after the user confirms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reservation_id": {"type": "string"},
                    "reason": {"type": "string", "enum": ["change_of_plan", "airline_cancelled_flight", "other"]}
                },
                "required": ["reservation_id", "reason"],
                "additionalProperties": False
            },
            "strict": True
        }
    }
]
```

### The model doesn't run tools, you do
```python
msg = resp.choices[0].message
if msg.tool_calls:
    messages.append(msg)  # append the assistant message with tool_calls FIRST
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)   # arguments is a STRING
        result = TOOL_REGISTRY[call.function.name](**args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
```

### Tools + `response_format` together
- Tools handle actions; `response_format` constrains only the **final text answer**.
- While the model is calling tools, `content` is usually empty and the schema doesn't apply.
- Set `parallel_tool_calls=False` with strict schemas (parallel calls may not match strict schemas).

> **Responses API difference:** the tool envelope is flat (`{"type": "function", "name": ..., "parameters": ...}`) and `response_format` moves to `text.format`.

## JSON Basics
- `json.loads(str)` → Python object; `json.dumps(obj)` → string. (`load`/`dump` = same but with files.)
- Invalid JSON → `json.JSONDecodeError`.

| JSON | Python |
|---|---|
| object `{}` | `dict` |
| array `[]` | `list` |
| string | `str` |
| number | `int` / `float` |
| `true` / `false` | `True` / `False` |
| `null` | `None` |

- A **JSON object** becomes a Python `dict`. A **Python object** is any value (everything in Python is an object).
- JSON's top level can be any value (object, array, string, number, null), but it's usually an object. OpenAI requires an object root, so wrap lists: `{"flights": [...]}`.
- `json.loads` gives dicts (`d["key"]`), not class instances (`obj.key`).

## Instruction-Tuned Models
- **Base model**: pretrained on internet text to predict the next token, so it just continues text.
- **Instruction-tuned**: further trained on *instruction → response* examples, so it follows requests (and chat formatting comes from this).
- Usually followed by **preference tuning** (RLHF / DPO).
- On Hugging Face: `Llama-3-8B` = base, `Llama-3-8B-Instruct` = instruction-tuned.
- Tool calling and structured output work well because models were trained on those formats.

## Reprompting Libraries (Instructor)
- A wrapper around the provider with adapters (OpenAI, Anthropic, Gemini, Ollama, ...).
- Takes a Pydantic model in `response_model`.
- Sends it using whatever the provider supports: `TOOLS`, `JSON_SCHEMA`, `JSON`, or `MD_JSON` (JSON in a markdown block, works with almost any model).
- Validates the output with Pydantic; on failure it **sends the error back and retries**, which is provider-agnostic.
- The model must be instruction-tuned so it can follow the "fix this" instructions.

## Reprompting vs. Constrained Generation

| | Reprompting (Instructor) | Constrained (OpenAI strict, Outlines) |
|---|---|---|
| Mechanism | Validate after, retry | Mask invalid tokens while generating |
| Shape guaranteed | Eventually (or gives up) | Always |
| Validates values | Yes (Pydantic validators) | Shape only |
| Works with | Any API/model | Provider support, or local models with logit access |

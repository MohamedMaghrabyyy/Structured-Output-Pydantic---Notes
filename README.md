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

# Instructor

Reprompting libraries such as Instructor are used to work with APIs that don't provide structured output, or only provide it for some models (e.g. Together AI). The model used must be instruction-tuned, though.

> **Instruction-tuned models:** A base model is pretrained on large amounts of text to predict the next token, so it just continues whatever text it's given. An instruction-tuned model is a base model that was further trained on *instruction → response* examples, so it follows requests instead of continuing them. Reprompting relies on the model following instructions like "return JSON" and "fix this validation error", so base models don't work well.
>
> On Hugging Face, for example, `Llama-3-8B` is the base model and `Llama-3-8B-Instruct` is the instruction-tuned one.

## How it works

It's a wrapper around the model provider, and it has adapters for different standards (the OpenAI SDK standard and others like Anthropic, Gemini, and Ollama).

It has a field called `response_model` that takes a Pydantic model. In OpenAI it's called `response_format`, but `create()` takes a JSON Schema dict, not a Pydantic model.

Instructor converts the Pydantic model into a JSON Schema and sends it using the best method the provider supports:

- **TOOLS**: sends the schema as a tool definition (the default for OpenAI).
- **JSON_SCHEMA**: uses the provider's native schema enforcement.
- **JSON**: uses the provider's JSON mode.
- **MD_JSON**: asks for JSON inside a markdown code block. This works with almost any model, which is why Instructor supports so many providers.

The validation and retrying happen locally in Python, not in the API, so reprompting works with any provider.

# OpenAI API Details

## JSON Mode

JSON mode is enabled with a field: `response_format={"type": "json_object"}`. "JSON" must also be mentioned somewhere in the messages, or the API returns an error.

JSON mode only guarantees that the output is **valid JSON**. It doesn't guarantee the keys, types, or structure, so the model can rename keys, nest things differently, or ignore formats. It's mostly legacy now and is only useful when the output shape is dynamic.

## Structured Outputs

Structured Outputs uses `response_format={"type": "json_schema", "json_schema": {...}}`.

When `strict` is `true`, OpenAI uses constrained decoding (the same idea as Outlines), so the output always matches the schema. The model can't add fields, skip fields, use wrong types, or use values outside an `enum`.

Strict mode has some rules:
- The root must be an object.
- Every property must be listed in `required`.
- `additionalProperties` must be `false` on every object.
- Optional fields are still required but nullable: `{"type": ["string", "null"]}`.
- Not all JSON Schema keywords are supported.

Strict mode guarantees the **shape**, not the **values**. The model can still return a well-formed but made-up value (like a reservation ID that doesn't exist), so values still need to be validated in code. If the model refuses a request, `message.refusal` is returned instead of the JSON.

Custom types (like a `Person`) can be defined once in `$defs` and reused with `$ref`:

```json
{
  "type": "object",
  "properties": {
    "lead_passenger": {"$ref": "#/$defs/person"},
    "other_passengers": {"type": "array", "items": {"$ref": "#/$defs/person"}}
  },
  "required": ["lead_passenger", "other_passengers"],
  "additionalProperties": false,
  "$defs": {
    "person": {
      "type": "object",
      "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"}
      },
      "required": ["name", "age"],
      "additionalProperties": false
    }
  }
}
```

## Tools (Function Calling)

The `tools` field takes a list of tools. Each tool is an envelope with a type, name, and description, and the JSON Schema goes in the `parameters` field:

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
    }
]
```

The model sees the tool names, descriptions, and parameter descriptions, so they act as part of the prompt.

The model doesn't run the tools. It returns `tool_calls`, where `function.arguments` is a JSON **string** that needs `json.loads`. The code runs the function and sends the result back as a message with `"role": "tool"` and the matching `tool_call_id`. The assistant message containing the `tool_calls` must be appended to the messages before the tool results.

Tools and `response_format` can be used together. The tools handle the actions, and `response_format` only applies to the final text answer. With strict schemas, `parallel_tool_calls=False` should be set, because parallel tool calls may not match strict schemas.

## `.create()` vs `.parse()` (OpenAI Python SDK)

| | `.create()` | `.parse()` |
|---|---|---|
| `response_format` takes | JSON Schema dict only | Pydantic class **or** dict |
| Passing a Pydantic class | Error, tells you to use `.parse()` | Converted to a JSON Schema automatically |
| What you get back | `message.content` (string) | `message.content` (string) **+** `message.parsed` (Pydantic object) |
| Need to `json.loads` yourself | Yes | No, the SDK does it |

`.parse()` is a wrapper around `.create()`. It converts the Pydantic class to a JSON Schema dict, calls `.create()`, then runs `json.loads` and Pydantic validation on the response.

```python
# .create(): schema dict in, string out
resp = client.chat.completions.create(..., response_format={"type": "json_schema", "json_schema": {...}})
data = json.loads(resp.choices[0].message.content)   # dict

# .parse(): Pydantic class in, Pydantic object out
resp = client.chat.completions.parse(..., response_format=Person)
person = resp.choices[0].message.parsed               # Person object
```

> The model always returns a **string**, even with structured output. The JSON is guaranteed to be valid and to match the schema, but converting it into a dict/object always happens locally (in your code or the SDK).

> `json.parse` doesn't exist in Python (that's JavaScript). The Python equivalent is `json.loads`.
Sometimes writing a regex manually can be particularly difficult.

Instead, we can provide a natural-language description of the desired output and specify additional constraints, such as the number of sentences or numbers.

A regex generator can then generate a regex that describes the required format, which can be used to constrain the model's generation.

# How Outlines Works

Outlines is a structured generation library that uses constrained decoding to limit the tokens (logits) the model can select during generation.

One way to understand this is through a **Finite State Machine (FSM)**:

- Each state represents the current position in the generation process.
- Depending on the current state, there is a set of valid tokens that can be generated next.
- Tokens that violate the defined constraints are masked out (their logits are effectively set to negative infinity).
- The model can only select from the remaining valid tokens.

This is the core idea behind Outlines: **constraining token selection during generation rather than validating and correcting the output afterward.**

### What Can We Use It For?

Regular expressions can describe many formally defined text patterns, allowing us to constrain generation to formats such as:

- Phone numbers.
- Email addresses.
- JSON.
- CSV.
- Other structured text formats.

We can also use more expressive formal grammars, such as Context-Free Grammars (CFGs), to describe more complex structures, including programming languages.

### Generating Regex Automatically

Sometimes writing a regex manually can be particularly difficult.

Instead, we can provide a natural-language description of the desired output and specify additional constraints, such as the number of sentences or numbers.

A regex generator can then generate a regex that describes the required format, which can be used to constrain the model's generation.

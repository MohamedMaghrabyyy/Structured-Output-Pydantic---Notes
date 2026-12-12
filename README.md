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

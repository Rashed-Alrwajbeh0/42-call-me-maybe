*This activity has been created as part of the 42 curriculum by ralrawaj.*

# Call Me Maybe

## Description

Call Me Maybe is a Python project that implements function calling using a small language model and constrained decoding. Its goal is to convert natural-language prompts into structured JSON function calls by selecting a function from a predefined list and extracting its parameters.

The program reads function definitions and user prompts from JSON files, validates their structure, and generates function calls using the model's token-level logits. It writes the results to a JSON file. It generates function calls rather than executing the selected functions.

## Instructions

### Requirements and installation

- Python (the version required by the project's `pyproject.toml`).
- `uv` for dependency and environment management.
- The project dependencies, including `llm_sdk`, NumPy and Pydantic.

From the root of the repository, install the dependencies:

```bash
make install
```

Alternatively:

```bash
uv sync
```

No separate compilation step is required.

### Execution

Run the program with its default input and output paths:

```bash
make run
```

Or run it directly:

```bash
uv run src/main.py
```

The default paths are:

| Purpose | Path |
| --- | --- |
| Function definitions | `data/input/functions_definition.json` |
| User prompts | `data/input/function_calling_tests.json` |
| Generated calls | `data/output/function_calls.json` |

Custom paths can be provided through command-line arguments:

```bash
uv run src/main.py \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

### Makefile commands

| Command | Purpose |
| --- | --- |
| `make install` | Install dependencies using uv. |
| `make run` | Execute the main script. |
| `make debug` | Start the debugger. |
| `make lint` | Run Flake8 and Mypy. |
| `make lint-strict` | Run Mypy in strict mode. |
| `make clean` | Remove Python and Mypy cache directories. |

## Algorithm explanation

The decoder combines a state-based generation process with token masking. Instead of allowing the model to generate the entire JSON response freely, the program constructs the JSON structure itself and uses the model to select the function name and generate parameter values.

### 1. Input validation

The validation module reads both JSON input files and uses Pydantic schemas to validate their structure. Function definitions contain a name, a description and a dictionary of parameters. The supported parameter types are `number`, `integer`, `string` and `boolean`. Each user prompt contains a `prompt` field.

### 2. Function selection

The decoder tokenizes the available function names using `llm_sdk`. During generation, it maintains a list of candidate function names and determines which token IDs can extend the generated prefix.

The model receives the function definitions, the user prompt context and the generated tokens. It returns logits for the vocabulary. Tokens outside the allowed set receive negative infinity, and the decoder applies softmax before selecting the highest-scoring token.

As tokens are generated, incompatible function candidates are discarded. When only one candidate remains, the decoder inserts its complete name into the JSON response and advances to parameter generation.

### 3. Parameter generation

The decoder retrieves the parameter definitions of the selected function and generates each value according to its declared type.

- **Number:** the token mask allows digits, a minus sign, a decimal point and a comma. The comma acts as a termination token. The generated value is converted to a Python float.
- **Integer:** uses the numeric token mask, but converts the generated value to a Python integer.
- **Boolean:** restricts generation to token IDs associated with `true`, `false` and the comma terminator.
- **String:** allows unrestricted token selection and uses `json.JSONDecoder().raw_decode()` to detect a complete JSON string, including escaped quotation marks.

The parameter names and JSON punctuation are inserted programmatically rather than generated freely by the model.

### 4. JSON construction and output

The original prompt is escaped with `json.dumps()` when constructing the response. Once all parameters have been generated, the decoder closes the JSON object and parses it using `json.loads()`. The resulting objects are collected into a list and saved using `json.dump()`.

The decoding process can be summarized as:

```text
Read and validate input files
          |
Tokenize available function names
          |
Select function using masked logits
          |
Read selected function parameters
          |
Generate values according to their types
          |
Construct and parse the JSON object
          |
Save all function calls to the output file
```

## Design decisions

- **State-based decoding:** separates function selection, JSON construction and parameter generation into smaller, manageable steps.
- **Token-level constraints:** reduce the model's available choices during function selection and numeric or Boolean generation.
- **Greedy selection:** chooses the highest-scoring allowed token instead of sampling randomly, making decoding deterministic for identical model logits.
- **Programmatic JSON construction:** avoids relying on the model to generate field names and structural punctuation correctly.
- **Pydantic validation:** provides structured input validation and helps detect malformed input before decoding begins.
- **NumPy:** provides numerical operations for softmax and logit processing.
- **Modular organization:** separates execution, validation, schemas and decoding into different Python modules.
- **uv:** manages dependencies and provides a consistent way to run the program and development tools.

### Project structure

```text
.
├── Makefile
├── README.md
├── src/
│   ├── main.py
│   ├── decoder.py
│   ├── schema.py
│   └── validation.py
└── data/
    ├── input/
    │   ├── functions_definition.json
    │   └── function_calling_tests.json
    └── output/
        └── function_calls.json
```

## Performance analysis

### Accuracy

Function-name masking limits the model to the supplied function candidates. Type-specific masks also reduce invalid token choices during parameter generation. However, syntactically valid output does not necessarily mean that the selected function or extracted values are semantically correct.

Accuracy depends on the model's ability to interpret the prompt and select the appropriate tokens. Decimal values, negative numbers, escaped strings and similar function names are particularly important cases to evaluate.

### Speed

The model is called repeatedly during token generation, making model inference the main computational cost. Function-name filtering can reduce unnecessary generation by completing the name when only one candidate remains.

The current implementation rebuilds and encodes prompt context during decoding and processes vocabulary-sized logit arrays. These operations introduce additional overhead. Potential improvements include caching repeated tokenization, avoiding unnecessary softmax computations when only the maximum score is needed, and using more efficient masking operations.

The main script measures elapsed execution time using `time.perf_counter()` and prints the result after execution.

### Reliability

Input validation and programmatic JSON construction improve structural reliability. Parsing completed responses with `json.loads()` helps detect invalid JSON before writing the output.

The token masks are not complete JSON grammars. For example, the numeric mask does not enforce every valid number format, and string generation depends on the model producing a complete JSON string. The decoding loops also do not currently enforce a maximum generation length. These are limitations that could be addressed with stricter grammar constraints, generation limits and more explicit error handling.

## Challenges faced

- **Function names with shared prefixes:** candidate filtering was used to progressively narrow the available function names according to generated tokens.
- **Numeric parameter extraction:** separate conversions for integers and floating-point numbers were introduced to preserve the intended parameter types. Decimal extraction remains an important accuracy test.
- **JSON quotation marks and escaping:** `json.dumps()` is used to escape the original prompt, while the JSON decoder is used to detect complete generated string values.
- **String capitalization:** explicit instructions were added to the model prompt to preserve the original capitalization and avoid changing extracted text.
- **Boolean token masking:** the Boolean mask was corrected to return a flat list of allowed token IDs instead of returning `None`.
- **Code quality:** Flake8 formatting issues and Mypy type errors were addressed during development.

## Testing strategy

The implementation was developed using manual tests, static analysis and Moulinette evaluation.

The following cases are important for validating the decoder:

| Test category | Examples |
| --- | --- |
| Function selection | Multiplication, greeting and even-number checks. |
| Numeric values | Integers, negative numbers and decimal values. |
| String values | Capitalization, spaces and escaped quotation marks. |
| Boolean values | `true` and `false`. |
| Input validation | Invalid JSON, missing files and malformed function definitions. |
| Output validation | Valid JSON structure, correct function names and parameter types. |

Run static analysis using:

```bash
make lint
make lint-strict
```

Where the Moulinette package and evaluation datasets are available, the generated output can be evaluated using:

```bash
uv run python -m moulinette grade_student_answers \
    data/output/function_calls.json --set=public
```

For each test, the generated function name and parameter values should be compared with the expected result. Accuracy can be calculated as the number of correct function calls divided by the total number of test cases. Execution time can be measured using the timing output from the main script.

## Example usage

Given the following example function definition:

```json
[
  {
    "name": "fn_multiply_numbers",
    "description": "Multiply two numbers.",
    "parameters": {
      "a": {"type": "number"},
      "b": {"type": "number"}
    }
  }
]
```

And the following input prompt:

```json
[
  {
    "prompt": "What is the product of 3 and 5?"
  }
]
```

Run:

```bash
make run
```

The expected output is:

```json
[
  {
    "prompt": "What is the product of 3 and 5?",
    "name": "fn_multiply_numbers",
    "parameters": {
      "a": 3.0,
      "b": 5.0
    }
  }
]
```

The output is a structured function call, not the result of executing the multiplication function.

## Resources

- [Python documentation](https://docs.python.org/3/)
- [Python JSON module](https://docs.python.org/3/library/json.html)
- [NumPy documentation](https://numpy.org/doc/stable/)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [Hugging Face text generation strategies](https://huggingface.co/docs/transformers/generation_strategies)
- [uv documentation](https://docs.astral.sh/uv/)
- [Flake8 documentation](https://flake8.pycqa.org/)
- [Mypy documentation](https://mypy.readthedocs.io/)
- The `llm_sdk` materials provided for the activity.

### Use of AI

ChatGPT was used as a learning and debugging assistant during the development of this project. It helped explain tokenization, logits, softmax, token masking and constrained decoding. It also assisted with debugging JSON escaping, investigating parameter extraction issues, reviewing Flake8 and Mypy errors, and formatting Python source code. AI assistance was also used to draft and organize this README based on the implementation and project requirements.

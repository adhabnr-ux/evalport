# Google ADK and agentevals EvalSet adapter

Export a static [Google ADK EvalSet](https://github.com/google/adk-python/blob/main/src/google/adk/evaluation/eval_set.py),
including [agentevals golden datasets](https://github.com/agentevals-dev/agentevals/blob/main/docs/eval-set-format.md),
to an EvalPort EvalSuite. Conversion is offline and accepts decoded JSON or an ADK
`EvalSet` object.

From this directory, install with `pip install -e .`. The `adk` extra adds Google
ADK if you want to load or validate typed models.

```python
import json
from pathlib import Path

from google_adk_openeval_adapter import from_openeval, to_openeval

source = json.loads(Path("golden.evalset.json").read_text())
suite = to_openeval(source)
Path("golden.evalport.json").write_text(json.dumps(suite, indent=2))

restored = from_openeval(suite)
assert restored == source
```

Each EvalCase becomes one TestCase with its user prompts in order. The terminal
expected response becomes `expected_output`, and expected tool names are listed
in turn order from ADK's tool-use lists or invocation events. The default
`human` grader marks cases for review. Supply an EvalPort grader object as
`grader=` to choose another grading rule. For decoded JSON, the older agentevals
examples using `case_id` and `agent_content` are also supported.

The exported suite includes the source fields under `metadata.google_adk`.
These fields retain per-turn golden responses, tool arguments and responses,
session state, rubrics, and multipart content. Review this metadata before
sharing a suite. The reverse conversion restores those fields, so edits to the
portable prompt and response fields do not change the restored ADK data. Keep
source metadata intact if you want to convert back.

Simulated conversations, empty datasets and user turns without usable text
raise an error. Portable fields carry text and tool names only. Scoring rules
and saved result exports are outside this dataset adapter's scope.

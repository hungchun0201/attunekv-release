# Data

Everything here is third-party benchmark material or model-generated text, redistributed under the terms below.
The repository's MIT license covers only the code.

| file | content | source and license |
|---|---|---|
| `GSM8K.jsonl` | the 1319 problems of the GSM8K test set, `{task_id, domain, question, gold, meta}` | [openai/grade-school-math](https://github.com/openai/grade-school-math), MIT |
| `MMLU.jsonl` | 153 MMLU test questions (the population of the paper's MMLU runs) | [hendrycks/test](https://github.com/hendrycks/test), MIT; taken via the CSVs bundled with RelayCaching |
| `HumanEval.jsonl` | the 164 HumanEval problems with their unit tests (`gold`) and entry points | [openai/human-eval](https://github.com/openai/human-eval), MIT |
| `PROTOCOL.json` | which task ids form each population, the seed, the generation cap and the decoding setting | this repository |
| `ttft_workload.jsonl` | 200 records of Llama-3.1-8B-Instruct agent outputs on MATH-500 problems, used only as realistic message text for the latency sweep (`bench_ttft.py`) | problems from [hendrycks/math](https://github.com/hendrycks/math) (MIT), outputs generated with Meta Llama 3.1 ("Built with Llama", [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)) |

The FullConnected role prompts under `prompts/` are the ones of the KVCOMM
(https://github.com/FastMAS/KVCOMM) and RelayCaching (https://github.com/YingshengGeng/RelayCaching, MIT) code
releases, reproduced verbatim so that the comparison runs the same agents: GSM8K and HumanEval follow KVCOMM,
MMLU follows RelayCaching, and `prompts/math_ttft_prompts.json` records the RelayCaching prompts that produced
`ttft_workload.jsonl`; both repositories build on AgentPrune
(https://github.com/yanweiyue/AgentPrune) and GPTSwarm (https://github.com/metauto-ai/GPTSwarm, MIT). RelayCaching
redistributes these prompts under the MIT license; KVCOMM and AgentPrune publish no license file, so the prompt
texts are reproduced here for research comparison with attribution to their authors. The Independent and
CollectiveImprovement role prompts are this repository's own.

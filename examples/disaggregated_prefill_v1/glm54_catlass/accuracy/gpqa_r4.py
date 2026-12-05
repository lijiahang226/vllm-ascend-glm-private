datasets = [
    {
        "abbr": "GPQA_diamond",
        "type": "ais_bench.benchmark.datasets.gpqa.GPQADataset",
        "name": "gpqa_diamond.csv",
        "reader_cfg": {"input_columns": ["question", "A", "B", "C", "D"], "output_column": "answer"},
        "infer_cfg": {
            "prompt_template": {
                "type": "ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate",
                "template": {
                    "round": [
                        {
                            "role": "HUMAN",
                            "prompt": "Answer the following multiple choice "
                            "question. The last line of your "
                            "response should be of the following "
                            "format: 'Answer: $LETTER' (without "
                            "quotes) where LETTER is one of ABCD. "
                            "Think step by step before answering.\n"
                            "\n"
                            "{question}\n"
                            "\n"
                            "A) {A}\n"
                            "B) {B}\n"
                            "C) {C}\n"
                            "D) {D}",
                        }
                    ]
                },
            },
            "retriever": {"type": "ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever"},
            "inferencer": {"type": "ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer"},
        },
        "eval_cfg": {
            "evaluator": {"type": "ais_bench.benchmark.datasets.gpqa.GPQAEvaluator"},
            "pred_postprocessor": {"type": "ais_bench.benchmark.datasets.gpqa.GPQA_Simple_Eval_postprocess"},
        },
    }
]

models = [
    {
        "attr": "service",
        "type": "ais_bench.benchmark.models.api_models.vllm_custom_api_chat.VLLMCustomAPIChat",
        "abbr": "glm54-catlass-r4",
        "path": "",
        "model": "glm54",
        "stream": True,
        "request_rate": 0,
        "use_timestamp": False,
        "retry": 2,
        "max_out_len": 131072,
        "batch_size": 16,
        "trust_remote_code": False,
        "generation_kwargs": {"temperature": 1.0, "top_p": 0.95, "seed": 0},
        "pred_postprocessor": {
            "type": "ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content"
        },
    }
]
summarizer = dict(attr="accuracy", summary_groups=[])

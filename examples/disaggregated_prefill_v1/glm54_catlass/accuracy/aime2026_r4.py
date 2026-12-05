datasets = [
    {
        "abbr": "aime2026",
        "type": "ais_bench.benchmark.datasets.aime2026.Aime2026Dataset",
        "reader_cfg": {"input_columns": ["problem"], "output_column": "answer"},
        "infer_cfg": {
            "prompt_template": {
                "type": "ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate",
                "template": {
                    "round": [
                        {
                            "role": "HUMAN",
                            "prompt": "\n"
                            "Solve the following math problem step "
                            "by step. Put your answer inside "
                            "\\boxed{}.\n"
                            "\n"
                            "{problem}\n"
                            "\n"
                            "Remember to put your answer inside "
                            "\\boxed{}.",
                        }
                    ]
                },
            },
            "retriever": {"type": "ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever"},
            "inferencer": {"type": "ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer"},
        },
        "eval_cfg": {
            "evaluator": {"type": "ais_bench.benchmark.datasets.math.MATHEvaluator", "version": "v2"},
            "pred_postprocessor": {"type": "ais_bench.benchmark.datasets.math.math_postprocess_v2"},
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
        "batch_size": 8,
        "trust_remote_code": False,
        "generation_kwargs": {"temperature": 0.6, "top_p": 0.95, "seed": 0},
        "pred_postprocessor": {
            "type": "ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content"
        },
    }
]
summarizer = dict(attr="accuracy", summary_groups=[])

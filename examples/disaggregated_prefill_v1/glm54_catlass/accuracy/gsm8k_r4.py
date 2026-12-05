datasets = [
    {
        "abbr": "gsm8k",
        "type": "ais_bench.benchmark.datasets.gsm8k.GSM8KDataset",
        "reader_cfg": {"input_columns": ["question"], "output_column": "answer"},
        "infer_cfg": {
            "prompt_template": {
                "type": "ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template.PromptTemplate",
                "template": {
                    "round": [
                        {
                            "role": "HUMAN",
                            "prompt": "Answer the following question.The "
                            "last line of the response should "
                            'follow this format: "answer:$ANSWER" '
                            "(without quotes), where ANSWER is a "
                            "number. Let's think step by step.\n"
                            "\n"
                            "Question: {question}",
                        }
                    ]
                },
            },
            "retriever": {"type": "ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever"},
            "inferencer": {
                "type": "ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer",
                "stopping_criteria": ["Question"],
            },
        },
        "eval_cfg": {
            "evaluator": {"type": "ais_bench.benchmark.datasets.gsm8k.Gsm8kEvaluator"},
            "pred_postprocessor": {"type": "ais_bench.benchmark.datasets.gsm8k.gsm8k_postprocess"},
            "dataset_postprocessor": {"type": "ais_bench.benchmark.datasets.gsm8k.gsm8k_dataset_postprocess"},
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
        "max_out_len": 2048,
        "batch_size": 16,
        "trust_remote_code": False,
        "generation_kwargs": {"temperature": 1.0, "top_p": 0.95, "top_k": 2, "seed": 0},
        "pred_postprocessor": {
            "type": "ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content"
        },
    }
]
summarizer = dict(attr="accuracy", summary_groups=[])

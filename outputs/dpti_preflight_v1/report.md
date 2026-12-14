# DPTI structural preflight

Ordered seed42 epoch 191. Validation only. No training, no test reads. No evidence of accuracy gains from this check.

All four outputs agree on 13446 rows. Open projection bypass verified. Gradient checks use synthetic inputs only.

~~~json
{
  "summary": {
    "baseline": {
      "macro_f1": 0.9791403291717622,
      "f1": {
        "Benign": 0.9736070381231672,
        "WebBased": 0.9341749323715058,
        "Spoofing": 0.967519402127048,
        "Recon": 0.9819542253521126,
        "Mirai": 1.0,
        "Dos": 0.9966055668703326,
        "DDos": 0.9985334171380683,
        "BruteForce": 0.9807280513918629
      },
      "confusion": [
        [
          2324,
          14,
          41,
          8,
          0,
          1,
          0,
          1
        ],
        [
          6,
          518,
          4,
          13,
          0,
          1,
          0,
          2
        ],
        [
          43,
          7,
          1683,
          3,
          0,
          0,
          1,
          2
        ],
        [
          11,
          25,
          10,
          2231,
          0,
          1,
          0,
          0
        ],
        [
          0,
          0,
          0,
          0,
          2400,
          0,
          0,
          0
        ],
        [
          0,
          1,
          0,
          6,
          0,
          1468,
          0,
          0
        ],
        [
          0,
          0,
          0,
          5,
          0,
          0,
          2383,
          0
        ],
        [
          1,
          0,
          2,
          0,
          0,
          0,
          1,
          229
        ]
      ],
      "errors": 210,
      "web_recon": [
        13,
        25
      ],
      "benign_spoof": [
        41,
        43
      ]
    },
    "eligible": 5734,
    "fallback": 7712,
    "exchange_max": 2.384185791015625e-07,
    "tolerance": 1e-05,
    "initial_max_score_error": 0.0,
    "arms": {
      "B1": {
        "nonzero": 5734,
        "mean_norm": 1.0181663400845367,
        "parameters": 1024
      },
      "B2": {
        "nonzero": 5734,
        "mean_norm": 1.8508714808220643,
        "parameters": 1024
      },
      "B3": {
        "nonzero": 4705,
        "mean_norm": 0.22559095369664087,
        "parameters": 1024
      }
    }
  },
  "checks": {
    "additive_max_error": 1.1920928955078125e-07,
    "interaction_max": 1.0723726749420166,
    "synthetic_gradient_norm": {
      "B1": 7.643381118774414,
      "B2": 11.751575469970703,
      "B3": 3.106917142868042
    },
    "overlap_direction_boundary_gap_checks": true
  }
}
~~~

| category | n | baseline F1 | candidate F1 | delta F1 [95% CI] | baseline BLEU-1 | candidate BLEU-1 |
|---|---|---|---|---|---|---|
| multi_hop | 69 | 0.2701 | 0.2493 | -0.0208 [-0.0669, +0.0277] | 0.2121 | 0.1998 |
| temporal | 72 | 0.3433 | 0.3399 | -0.0034 [-0.0728, +0.0642] | 0.2962 | 0.2775 |
| open_domain | 18 | 0.0218 | 0.0924 | +0.0706 [-0.0022, +0.1935] | 0.0151 | 0.0758 |
| single_hop | 198 | 0.4073 | 0.3835 | -0.0238 [-0.0676, +0.0197] | 0.3568 | 0.3359 |
| adversarial | 107 | 0.3435 | 0.3375 | -0.0060 [-0.0974, +0.0858] | 0.3295 | 0.3122 |
| overall | 464 | 0.3473 | 0.3349 | -0.0124 [-0.0436, +0.0188] | 0.3063 | 0.2911 |

Adversarial, refusal reading (picked 'Not mentioned'): baseline 0.6822, candidate 0.7290, delta +0.0467 [-0.0467, +0.1308]. The F1 row above is the paper's reading (scored against the trap text).

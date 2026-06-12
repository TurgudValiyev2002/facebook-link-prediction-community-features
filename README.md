# Facebook Link Prediction with Random and Hard Negatives

![Random vs hard negatives](results/random_vs_hard_negative_ap.png)

## Motivation

Social link prediction can look too easy if negative examples are sampled randomly. A better evaluation also tests hard negatives: node pairs that share friends but are not connected.

## Dataset and Method

We used the real SNAP Facebook combined graph. Positive examples are observed edges. We evaluate two negative settings:

- Random non-edges: easy negatives sampled from disconnected node pairs.
- Hard two-hop non-edges: harder negatives where two nodes share at least one neighbor but do not have an observed edge.

Methods: common neighbors, Jaccard, Adamic-Adar, preferential attachment, and a logistic feature model.

## Results

| negative_setting | method | roc_auc | average_precision | precision_at_100 | precision_at_250 | precision_at_500 |
| --- | --- | --- | --- | --- | --- | --- |
| hard_two_hop | logistic_feature_model | 0.8861 | 0.8911 | 1.0000 | 0.9880 | 0.9740 |
| hard_two_hop | adamic_adar | 0.8704 | 0.8722 | 1.0000 | 0.9760 | 0.9540 |
| hard_two_hop | common_neighbors | 0.8602 | 0.8595 | 1.0000 | 0.9760 | 0.9460 |
| hard_two_hop | jaccard | 0.8133 | 0.8035 | 0.9400 | 0.9360 | 0.9020 |
| hard_two_hop | preferential_attachment | 0.8098 | 0.8230 | 1.0000 | 0.9760 | 0.9400 |
| random_nonedge | adamic_adar | 0.9952 | 0.9944 | 1.0000 | 1.0000 | 0.9980 |
| random_nonedge | logistic_feature_model | 0.9948 | 0.9947 | 1.0000 | 1.0000 | 1.0000 |
| random_nonedge | common_neighbors | 0.9942 | 0.9924 | 1.0000 | 1.0000 | 0.9960 |
| random_nonedge | jaccard | 0.9919 | 0.9916 | 1.0000 | 1.0000 | 1.0000 |
| random_nonedge | preferential_attachment | 0.8375 | 0.8566 | 0.9900 | 0.9840 | 0.9700 |

![Facebook graph sample](results/facebook_graph_sample.png)

## Interpretation

Random non-edges make the task almost too easy because many sampled pairs are structurally far apart. Hard two-hop negatives are more realistic and reduce the best average precision to 0.8911. The logistic model performs best in the harder setting because it combines multiple graph signals.

## Limitations

This is still static hidden-edge prediction. A future-link prediction study would need time-stamped network snapshots.

## How To Run

```bash
pip install -r requirements.txt
python 1_facebook_link_prediction_community_features.py
```

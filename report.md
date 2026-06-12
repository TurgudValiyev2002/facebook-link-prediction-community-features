# One-Page Report: Facebook Link Prediction with Hard Negatives

## Motivation

We improved the link-prediction evaluation because random non-edges can make the task unrealistically easy.

## Dataset and Method

The project uses the real SNAP Facebook combined graph. We compare random non-edge negatives with hard two-hop negatives. Methods include common neighbors, Jaccard, Adamic-Adar, preferential attachment, and logistic regression over graph features.

## Results

With random non-edges, Adamic-Adar and the logistic model reach about 0.995 ROC-AUC. With hard two-hop negatives, the best method is the logistic feature model with 0.8861 ROC-AUC and 0.8911 average precision.

## Interpretation

The score drop is important. It shows that link prediction quality depends strongly on how negative examples are chosen. Hard negatives are more useful for judging whether the model can separate plausible missing links from non-links.

## Conclusion

The upgraded project is more credible because it reports both easy and hard negative settings instead of only near-perfect random-negative scores.

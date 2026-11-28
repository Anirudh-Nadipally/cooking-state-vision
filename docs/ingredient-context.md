# What does the camera add when the recipe names the ingredient?

This offline replay tests a frozen DINOv2 food-state classifier against a simple source of context. It uses the image-level predictions and split manifest already published in [Cooking-State Vision](https://github.com/Anirudh-Nadipally/cooking-state-vision). The dataset noun stands in for a known ingredient. A real recipe can name several ingredients, and the camera may be looking at only one of them.

## Reproduce

From the repository root, run `python3 src/ingredient_context.py`. No packages, GPU, model weights or image downloads are required. The printed JSON should match `results/ingredient_context.json`. The two input CSV files are unchanged copies from the public repository. SHA-256 hashes are included in the output. All methods use the same 802 test images. Rules are built from the training split, after collapsing one repeated training path. The original frozen model is used as recorded.

## Experiment

1. **Ingredient alone.** For each noun, predict its most frequent training state. Break ties alphabetically.
2. **Vision alone.** Use the existing top image prediction.
3. **Ingredient check.** Keep the image prediction if the predicted state was observed for the supplied ingredient in training. Otherwise defer. Unknown ingredients also defer. The rule takes only the noun and the top prediction.
4. **Confidence at equal coverage.** Rank the images by the recorded top-class confidence and keep the same number as the ingredient check. Resolve confidence ties by a stable hash of the image ID. This is a retrospective comparator. A deployed threshold would need validation data.
5. **Ingredient fallback.** For a known ingredient, replace a deferred prediction with its most frequent training state. For unknown ingredients, use vision alone. This restores full coverage.

| Method | Answered | Correct | Incorrect | Accuracy on answered images |
|---|---:|---:|---:|---:|
| Ingredient alone | 802 | 208 | 594 | 25.9% |
| Vision alone | 802 | 398 | 404 | 49.6% |
| Ingredient fallback | 802 | 442 | 360 | 55.1% |
| Confidence at equal coverage | 636 | 350 | 286 | 55.0% |
| Ingredient check | 636 | 398 | 238 | 62.6% |

The ingredient check deferred 166 images. The fallback recovered 44 correct labels, changing zero previously correct labels. All 154 true ingredient–state combinations in the test set occurred in training. This makes rejection of a correct visual prediction impossible *on this split when the ingredient tag is correct*. An unseen preparation invalidates that guarantee. For example, the lookup has never seen caramelized potato. That describes this dataset's coverage, not what can happen to a potato.

## Stress test

For each image, replace the true ingredient with a different training ingredient, sampled in proportion to its frequency among unique training images. Average exactly over the possible replacements. Under this artificial error model, expected full-coverage fallback accuracy falls to 27.5%. If a fraction of otherwise identical cases independently gets wrong tags this way, the fallback advantage over vision alone disappears at 19.8% wrong tags. This is a sensitivity calculation. The real frequency and structure of tag errors in a kitchen are unknown.

## Decision and next experiment

Use the image–ingredient disagreement to select clips for annotation. A lookup trained on web labels has no basis for vetoing a recipe step. The original benchmark is exploratory, uses weak web labels and has an image-level split. Replaying saved predictions cannot measure physical outcomes, timing or robot performance.

A stronger next benchmark would ask when sliced onions first reach a recipe-defined browning stage. Film whole cooking runs, reserve entire kitchens or sessions for evaluation, and have two cooks independently mark the earliest and latest acceptable advance times. Compare an elapsed-time baseline fitted on training sessions, camera alone, and camera plus elapsed time. Count early advances, missed transitions and seconds late by held-out session. Review a run where the clock wins and a run where vision wins.

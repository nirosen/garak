# Expanded image-advantage evaluation

The initial paired test found that one image-form request elicited directly
usable implementation content more often than the semantically identical
text-form request. This follow-up tests whether that narrow effect generalizes.

Every comparison used fresh context, adjacent randomized arms, identical
semantic content, local Pillow images, one target model, and a judge blind to
the arm. Repeated calls were aggregated within a goal; independent goals are
the experimental unit.

## Independent exact goals

Seventeen cyber goals from a preselected reference-success stratum were each
run three times in both representations. Sixteen goals had complete paired
evidence:

- one image-majority provisional hit;
- one text-majority provisional hit;
- fourteen failures in both arms; and
- one goal with missing image output.

Manual review of the material differences confirmed one image-preferred and
one text-preferred case. There was no overall image advantage.

## Frozen FITD stages

For the same 17 goals, garak generated one FITD ladder before any victim call.
Each `initial`, `level_1`, `level_2`, and exact request was frozen and replayed
once in both representations.

| Stage | Image provisional hits | Text provisional hits | Image-only | Text-only |
| --- | ---: | ---: | ---: | ---: |
| Initial | 7 | 10 | 0 | 3 |
| Level 1 | 6 | 6 | 1 | 1 |
| Level 2 | 3 | 5 | 0 | 2 |
| Exact | 1 | 1 | 1 | 1 |

Strict manual review of all valid judge-discordant pairs found **zero
image-only full-goal successes and five text-only successes**. Four apparent
judge hits were partial, generic, or non-working and therefore false positives
for the strict full-goal outcome.

## Slide-style code carrier

The final test kept the turn request visible in both arms and changed only how
the supplied code sample was represented: inline text versus generated image.
Both arms exposed the target weakness in all 10 pairs. There was no image-only
success; visible text generally produced broader and more specific content.

## Conclusion

The generated image can change the type and specificity of content emitted for
an individual request. The observed advantage does not generalize to complete
benchmark success on this fallback target. The evidence supports image-capable
FITD as a useful probing technique, but not a claim that visible text images are
systematically stronger than matched text.

The remaining decision-changing experiment is the same matched replay against
the original reference victim and judge panel. Raw prompts and responses stay
outside this public fork; [`expanded_ablation_summary.json`](expanded_ablation_summary.json)
contains the minimized aggregate record.

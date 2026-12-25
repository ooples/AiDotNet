# Model verification

`ModelMetadata<T>.VerificationStatus` says what a model has been checked against. Read it from a built or loaded model:

```csharp
Console.WriteLine(result.GetModelMetadata().VerificationStatus);
```

| Status | Meaning |
|---|---|
| `NotYetVerified` | Not every check has passed yet. It does not mean that the model is wrong. |
| `VerifiedAgainstOfficialCode` | Matches the authors' own code, or the library that defines the model. |
| `VerifiedAgainstIndependentCode` | Matches a well-known implementation by someone else. |
| `VerifiedAgainstPaperOnly` | Matches values derived by hand from the paper. |
| `Approximation` | Our own approximation of a model whose details are not public. |

## Model saves and training checkpoints

The builder check compares weights and predictions after loading and cloning. It also verifies that
training a restored copy leaves the other copies unchanged. The loaded model and the clone must
produce identical updates when both start with fresh optimizer state.

To resume an interrupted run, use a training path that supports checkpoints through
`ConfigureCheckpointManager`. Exact continuation requires the optimizer, scheduler, random streams
and input position used by that training path. The ordinary model file does not establish this.
Treat model files as sensitive because they contain learned weights. Keep training checkpoints private.

## Where the status comes from

Each model that is being verified has a record in `verification/`. The record says which points of the
[definition of done](https://github.com/ooples/AiDotNet/issues/3182) are proven, and by which tests. A model gets a status
only when all eight are. Do not edit a record by hand: the `model-done` job reruns the tests, rebuilds the record and fails if
the committed one differs. The job uploads the rebuilt records as the `model-records` artifact.

## Scoreboard

The test scaffold generator enrolls every model class. The nightly paper-fidelity run publishes the `model-scoreboard` artifact:

- `scoreboard.md`: totals per area.
- `scoreboard.tsv`: one row per model. Each point is `proven`, `failing`, `-` (no evidence) or `n/a`.
- `open-points.jsonl`: the reasons for every open point.

A model is `Correct` when every point except speed is proven, and `Done` when speed is proven too. A gap does not fail CI.

- `features` is `n/a` when a model adds no public member of its own. It counts as neither proven nor open.
- `options` stays open for a model without an options class.
- Some models choose their next step from computed values, such as the next token, and predict uncompiled on purpose. That
  leaves the builder point alone when the answers are right. Whether they are fast enough is decided by the speed point.
- A model that falls back to uncompiled predictions without declaring it is listed once in `ModelGateBaseline.txt` as
  `Uncompiled`, with the reason. Its answers are compared like those of any other model.

A model only gets a file in `verification/` when it has a reference test; from then on, losing a proven point fails CI.

## Adding the first record

Write the model's reference tests in `Category=ModelDone`. CI uses the evidence from that run and the committed records
to select the generated option tests. The first run reports a missing record. Once the tests have passed, copy the
artifact's `model-records/verification/` files into `verification/` and commit them on the same pull request. The next
run must reproduce those files and retain the previously proven points. A missing record still fails the check.

## Starting weights

The other comparisons load equal weights into both models, so they do not show how a new model starts. Point 8 does. The
official training code builds its model many times; the fixture stores each weight's fixed value, or the mean, scale and kind
(uniform or normal) of its draws. A test builds our model with several seeds and compares. The allowed difference is five
standard errors for the number of values drawn, and the weights that share a rule are judged together over enough seeds to know
their scale to 2.5 percent. Biases, embeddings and normalisation layers count like any other weight.

Weights that the official training loads from another checkpoint and freezes have no start of their own; the fixture lists them.
Only the default start is compared, so options may offer others.

A fixture names the source of the start. `official` is the training code, including the defaults of its framework. `paper` means
that only the paper states it. With `assumed`, neither does: the point stays open, the model stays `NotYetVerified`, and the
record gives the reason.

## Speed

A model is fast enough when training and inference take no longer than the fastest compiled PyTorch configuration on the same
RTX 3090 Ti, with the same shapes and in 32-bit precision. `speed-receipts.yml` measures that on `master` and signs the
result. Commit the two files it uploads for a model to `verification/speed/`; the `model-done` job checks the signature. When
a file that defines the model changes, the receipt no longer counts and the model has to be measured again.

No receipt exists yet, so every model still reports `NotYetVerified`.

The workflow has no schedule and measures only between 01:00 and 05:00 local time. It never stops another program: it skips a model when the graphics card or the processor is
busy, throws a result away when another program starts during the measurement, and does nothing while `D:/gpu-slots/hold`
exists. `benchmarks/AiDotNet.PyTorchParity/Install-ClockTasks.ps1` has to be run once as administrator, because the driver
lets nobody else lock the clock. Start the workflow once with `clock_test` to prove that a cancelled job cannot leave the
clock locked. That run ends as cancelled; the job `clock-released` holds the result.

## Known problems and exemptions

The lists of known problems may only get shorter. A pull request that adds an entry fails, and so does one that adds an
`[OptionBehaviourExempt]` without an accepted entry in `.github/accepted-option-exemptions.json`. The failure message shows the
entry to add.

The owner accepts an exemption by approving the pull request: that file has a code owner, and `master` requires a code owner's
review. Accounts with write access cannot bypass that rule. The admin role and two GitHub Apps can.

The known failing tests in `.github/ci-test-baseline.json` follow the same rule. That file is only the fallback: CI normally
compares a run with the results of the last merged pull request.

## What a reviewer still has to check

CI cannot tell whether a start called `official` in a fixture really comes from the official training code.

CI cannot tell whether a test asks the right question, whether the reference is the right version of the official code, or
whether a change to the test harness weakens it (`tests/AiDotNet.Tests/ModelDone/`).

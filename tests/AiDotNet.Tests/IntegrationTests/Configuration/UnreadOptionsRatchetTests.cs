using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.PhysicsInformed.PDEs;
using AiDotNet.PhysicsInformed.PINNs;
using AiDotNet.PhysicsInformed.ScientificML;
using AiDotNet.Tests.Helpers;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;
using Xunit;
using Xunit.Abstractions;
using static AiDotNet.Tests.UnitTests.Finance.FinancialAgentTestKit;

namespace AiDotNet.Tests.IntegrationTests.Configuration;

/// <summary>
/// Ratchets the options surface that <see cref="OptionsSurfaceRatchetTests"/> cannot see.
/// </summary>
/// <remarks>
/// <para>
/// Both metrics in <see cref="OptionsSurfaceRatchetTests"/> count DEFAULTED CONSTRUCTOR
/// PARAMETERS. Driving them to their floor would leave the larger half of #2090 untouched,
/// because a property that is declared and then read by nobody is invisible to a parameter
/// count. That is the worse defect of the two: a constructor parameter at least does something,
/// whereas an unread property advertises configurability that does not exist.
/// </para>
/// <para>
/// <b>Why IL and not a text search.</b> Every previous count in this issue was produced by a
/// regular expression over C# source, and every one of them was an undercount -- 205 to 470, 806
/// to 1067, 97 to 408, 63 to 110 -- each time because the pattern was narrower than the defect.
/// Generic type arguments alone defeated three separate tools. Reading the compiled IL asks the
/// question the source cannot be trusted to answer: does any method in the assembly actually
/// CALL this property's getter?
/// </para>
/// </remarks>
public class UnreadOptionsRatchetTests
{
    /// <summary>
    /// Options properties whose getter is called from nowhere in the product assembly.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Lower this deliberately as the surface shrinks, exactly like the constructor ratchets.
    /// It must never rise: a new unread property is a new instance of the defect.
    /// </para>
    /// <para>
    /// The three standing at the time of writing, and why each is here rather than fixed:
    /// </para>
    /// <list type="bullet">
    /// <item><description>
    /// <c>MatryoshkaEmbeddingOptions.MaxEmbeddingDimension</c> — the model bounds requested
    /// dimensions against an inherited <c>EmbeddingDimension</c> instead. One of the two is
    /// redundant and deciding which needs the embedding family looked at as a whole.
    /// </description></item>
    /// <item><description>
    /// <c>AudioVisualEventLocalizationOptions.LearningRate</c> — the unread-rate defect, one
    /// instance of which survived the sweep across 127 models.
    /// </description></item>
    /// <item><description>
    /// <c>ProgressiveGANOptions.LearningRateDecay</c> — set to 0.9999 in the constructor and
    /// consulted by nothing; the GAN training loop needs checking before it is wired or dropped.
    /// </description></item>
    /// </list>
    /// <para>
    /// Three more were deleted outright rather than counted: <c>InputType</c> on
    /// ProgressiveGANOptions, BigGANOptions and SAGANOptions duplicated
    /// <see cref="AiDotNet.NeuralNetworks.NeuralNetworkArchitecture{T}"/>'s own property, which is
    /// the authority on a model's input shape.
    /// </para>
    /// <para>
    /// Raised 3 -> 35 when the scan stopped counting getter calls made from inside the options
    /// hierarchy itself. That is not a regression: nothing became unread, 32 properties that were
    /// ALREADY unread stopped being hidden by their own class's copy constructor. The old number
    /// was measuring the wrong thing, and a metric that flatters itself is worse than a high one.
    /// </para>
    /// <para>
    /// What it exposed, in descending size: ConcertoOptions 10 (a self-supervised pretraining
    /// configuration -- teacher momentum, loss weights, upcast levels -- that the model never
    /// consults), FinchOptions 6 (Beta1, Beta2, WeightDecay and the gradient-clipping pair, none
    /// of which reach an optimizer), WhisperOptions 5 and AudioGenOptions 4 (ONNX component paths
    /// that nothing loads), TtsOptions 2, then eight singles. Each is the defect #2090 calls the
    /// worse of the two: a property that advertises configurability which does not exist.
    /// </para>
    /// <para>
    /// Every one of these is real work, not an accounting artefact. Lower this as they are wired
    /// in or deleted.
    /// </para>
    /// <para>
    /// This briefly read 517, and that number was an artefact of this test, not a fact about the
    /// codebase. Re-parenting <c>FinancialNeuralNetworkOptions</c> brought the tabular and
    /// synthetic-data options into scope, and because those classes are GENERIC the raw-token
    /// comparison then in use could not match a single read of them — see the remarks on
    /// <c>ScanCalledGetters</c>. They were reported wholly unconsumed while their models read them
    /// constantly: <c>CTGANGenerator</c> reads <c>EmbeddingDimension</c> nine times.
    /// </para>
    /// <para>
    /// 112 of 1236 declared getters is the measured figure once call sites resolve properly, and
    /// it agrees with the source property by property — <c>CTGANOptions</c> now reports exactly
    /// one unread member, <c>Epochs</c>, which is the one a grep of <c>CTGANGenerator</c> also
    /// finds zero reads of.
    /// </para>
    /// <para>
    /// Worth recording about how the wrong number survived as long as it did: a conservation check
    /// confirmed the rise (482) could not exceed the newly-visible getters (488), and it did not.
    /// That check passes whether the properties are genuinely unread or systematically mis-scanned
    /// — it bounds magnitude, never correctness. Reading one model and comparing it against the
    /// claim is what exposed it.
    /// </para>
    /// <para>
    /// 112 -> 97 with the duplicate-clipping cluster. <c>EnableGradientClipping</c> and
    /// <c>MaxGradientNorm</c> were deleted from TabROptions, FinchOptions, FTTransformerOptions,
    /// TabNetOptions and TabMOptions: they duplicated the <c>MaxGradNorm</c> inherited from
    /// <c>ModelHyperparameterOptions</c>, which already documents zero-or-negative as "off", so
    /// the separate boolean expressed no state the single double could not. TabNet's published
    /// bound of 2.0 moved onto <c>MaxGradNorm</c> in a new parameterless constructor rather than
    /// being dropped. <c>WeightDecay</c> was wired instead of deleted — TabR, TabM and GANDALF
    /// each built a BARE <c>AdamOptimizer</c>, so it reached nothing; they now build AdamW, whose
    /// learning-rate default is identical, and Finch built no optimizer at all.
    /// </para>
    /// <para>
    /// Found while doing it, and fixed with it: none of those Clone()/copy constructors carried
    /// the INHERITED MaxGradNorm, so a clone silently reset it. That was survivable while each
    /// class had its own duplicate shadowing it, and became a live defect the moment the
    /// duplicate was removed — the same copy-constructor hazard this file already documents,
    /// reached from the opposite direction.
    /// </para>
    /// <para>
    /// 97 -> 66 across two clusters and one detector repair.
    /// </para>
    /// <para>
    /// <b>Epochs, 21 synthetic-data generators.</b> Each declared a per-model published value
    /// (TimeGAN 2000, MedGAN and TabDDPM 1000, TabFlow 500, AutoDiffTab 200, three at 100, the rest
    /// 300) while <c>Fit</c> and <c>FitAsync</c> took <c>epochs</c> as a REQUIRED argument, so none
    /// of them could ever apply -- the doc examples showed both at once. The parameter is now
    /// <c>int? epochs = null</c> resolving to the options value. Deliberately not a sentinel
    /// (<c>int epochs = 0</c> plus <c>epochs &gt; 0 ? epochs : _options.Epochs</c>): that is the
    /// shape removed from CSDI and its siblings in the previous commit, where it made the options
    /// value reachable only by passing zero. TabSyn held the same defect in MIRROR form --
    /// <c>_options.VAEEpochs &gt; 0 ? _options.VAEEpochs : epochs</c>, always true because
    /// VAEEpochs defaults to 100, so the caller's required argument was dead.
    /// </para>
    /// <para>
    /// <b>The tabular cluster.</b> <c>HiddenVectorActivation</c> now reaches the hidden dense
    /// layers of SAINT, TabDPT, TabPFN, Mambular and AutoInt, and <c>FeedForwardDimension</c>
    /// replaces a hardcoded <c>* 4</c> in four builders -- the literal that had been shadowing the
    /// declared multiplier. Fixing that exposed a second defect: <c>FeedForwardDimension</c> was
    /// computed from <c>EmbeddingDimension</c> on SAINT and TabTransformer, which those models
    /// never pass to layer construction, so the computed 128 bore no relation to the 512 actually
    /// built. It now derives from <c>HiddenDimension</c> and every value is unchanged at runtime.
    /// Three properties were DELETED rather than wired, having nothing to wire to: NODE's
    /// <c>HiddenVectorActivation</c> (a tree ensemble plus an output projection has no hidden
    /// activation) and TabR's feed-forward pair (its builder has no transformer feed-forward).
    /// </para>
    /// <para>
    /// <b>The detector under-reported its own fix.</b> Following computed properties required
    /// walking options-class getters, which are otherwise skipped. The first attempt kept the
    /// existing <c>seen</c> set -- keyed on the CALL TARGET and used to skip work -- and the count
    /// rose to 156: whichever walker reached a getter token first claimed it, so a read from
    /// inside an options class recorded its edge and every later read of that property BY A MODEL
    /// was skipped before it could be counted. 83 genuinely-read properties reported as unread.
    /// The repair caches the resolution instead of the decision. Worth keeping in mind here: this
    /// is the second dedup-shaped under-report in this file, after raw metadata-token comparison
    /// once made every generic options class read as 100% unread.
    /// </para>
    /// <para>
    /// The drop from 73 to 66 is exactly 3 deletions plus 4 false positives removed
    /// (FeedForwardMultiplier on SAINT, TabDPT, TabPFN and TabTransformer, each consumed through
    /// the computed property). Matching the prediction to the property is what shows the
    /// propagation reaches what it was built for and nothing else.
    /// </para>
    /// <para>
    /// OPEN: <c>NODEOptions.HiddenActivation</c> is as unwired as the vector sibling just deleted
    /// -- NODENetwork reads no activation at all -- yet it is not reported. It is not in
    /// <see cref="ReflectivelyUsed"/>, the property collection applies no type filter, and the
    /// generated clone registry mentions the name only as a string literal. Something marks it
    /// read and the path was not identified; until it is, this count may UNDER-report.
    /// </para>
    /// <para>
    /// 66 -> 50 with the Concerto and audio clusters.
    /// </para>
    /// <para>
    /// <b>Concerto, 10.</b> The properties configured a self-supervised pretraining pipeline whose
    /// pieces all existed -- two objectives, a paired-view type, a teacher EMA -- referenced only
    /// by each other, with no orchestrator. A closed ring of mutually-referencing types is the
    /// signature of an unimplemented subsystem, and it makes the decision "implement or remove a
    /// feature" rather than "wire a property". Both objectives also computed in raw <c>double</c>
    /// and returned a bare scalar, so a training loop built on them would have run, reported a
    /// falling number, and updated nothing; they were rewritten in engine operations first.
    /// <c>Pretrain</c> is covered by a test asserting the loss FALLS, which the non-differentiable
    /// version would have failed and a "does it run" assertion would not.
    /// </para>
    /// <para>
    /// <b>Audio, 11.</b> Three shapes, each treated on its merits. <c>ReturnTimestamps</c> now
    /// lives once on <c>AudioNeuralNetworkOptions</c> with a resolver on the shared base: all 104
    /// ISpeechRecognizer implementations already branched on the flag, but it arrived only as a
    /// method parameter defaulting to false, so no model could be CONFIGURED to return timestamps.
    /// <c>OnnxOptions</c> fell back to <c>new OnnxModelOptions()</c> instead of the declared
    /// property -- AudioGen passed no options to any of its three sessions at all. The six ONNX
    /// model-path properties were DELETED: each duplicates a required constructor parameter, and a
    /// file the caller must supply is an input rather than a tunable.
    /// </para>
    /// <para>
    /// Beware when auditing these: <c>CLAPModelOptions</c> declares a <c>TextEncoderPath</c> of its
    /// own that IS read, so a name-only scan reports readers for AudioGen's that belong to a
    /// different class entirely.
    /// </para>
    /// <para>
    /// 50 -> 46: four more ONNX model-path properties, all WRITE-ONLY. SpeakerVerifier and
    /// SpeakerEmbeddingExtractor each assigned <c>_options.X = modelPath</c> in the constructor and
    /// then used a local field, so the property existed only to be written to -- the comment above
    /// one of them explained that the options object was copied first so the write could not mutate
    /// the caller's, which is careful handling of a value nobody reads.
    /// </para>
    /// <para>
    /// Whisper's Encoder/DecoderModelPath are in this count twice over. They were deleted once,
    /// then silently restored when a <c>git checkout --</c> recovered this file from a bad regex
    /// edit, and the revert reached the commit. Nothing noticed until this ratchet listed them
    /// again -- worth remembering that recovering one file from HEAD undoes every earlier edit to
    /// it, not only the damage being reverted.
    /// </para>
    /// <para>
    /// 46 -> 40, applying the rule this branch has used throughout: WIRE a declared value if the
    /// architecture can honour it, DELETE it if the architecture has no mechanism for it.
    /// </para>
    /// <para>
    /// Wired: <c>FTTransformerOptions.LayerNormEpsilon</c> (LayerNormalizationLayer has a
    /// <c>(featureSize, epsilon)</c> overload) and <c>TabDPTOptions.UseLayerNorm</c> (the paper
    /// makes the final norm optional, so that is where the switch belongs).
    /// </para>
    /// <para>
    /// Deleted: <c>AttentionDropoutRate</c> and <c>ResidualDropoutRate</c> on FTTransformer and
    /// <c>AttentionDropoutRate</c> on SAINT -- all three route through TransformerEncoderLayer,
    /// which takes <c>(numHeads, feedForwardDim)</c> and implements no dropout at all, so there is
    /// no stage to configure.
    /// </para>
    /// <para>
    /// Wiring TabDPT's UseLayerNorm into only the estimator path pushed
    /// <c>TabularDualImplementationTests</c> from 49 to 50 within the same batch, which is the
    /// dual-implementation guard catching the exact defect it was built for in a fresh change. The
    /// LayerHelper path was wired too and the count returned to 49.
    /// </para>
    /// <para>
    /// 40 -> 20, the largest single drop since the detector was repaired. Nineteen came from the
    /// synthetic-data generators and a handful of single-property models; one came from repairing
    /// this scan again.
    /// </para>
    /// <para>
    /// Wired: <c>GOGGLE</c> KLWeight (the ELBO's KL term entered the loss at weight 1.0 while the
    /// options declared 0.1) and BatchSize; <c>MedGAN</c> BatchNormDecay (the generator's
    /// BatchNorms took the layer's 0.9 default, not the paper's declared 0.99);
    /// <c>OCTGAN</c> GradientPenaltyWeight; <c>TabFlow</c> Sigma (the probability path was built
    /// with sigma implicitly 0); <c>AutoDiffTab</c> BetaSchedule; <c>TabLLMGen</c>,
    /// <c>REaLTabFormer</c> and <c>TabTransformerGen</c> DropoutRate, plus TabTransformerGen
    /// BatchSize; <c>ProgressiveGAN</c> InitialLearningRate and LearningRateDecay (both were
    /// private consts shadowing the options that already declared them); <c>LiquidStateMachine</c>
    /// ReadoutLearningRate (its Adam was built BARE, and in an LSM the readout is the only trained
    /// part, so that rate is the whole of what training responds to).
    /// </para>
    /// <para>
    /// <c>OCTGAN</c> is the one that was not a wiring. Its summary has always advertised "WGAN-GP
    /// training", its <c>#region Gradient Penalty</c> stood empty, and the critic was kept
    /// Lipschitz by weight clipping against a hardcoded <c>GanClip = 0.01</c>. The penalty is now
    /// implemented against the repo's existing double-backprop pattern
    /// (<c>WGANGP.TrainCriticBatchWithGP</c>, inner tape with <c>createGraph: true</c>) and the
    /// clipping removed, because Gulrajani et al. 2017 replace clipping with the penalty rather
    /// than combining them.
    /// </para>
    /// <para>
    /// Deleted: <c>TimeGANOptions.NumFeatures</c>, which was <c>public new int</c> shadowing
    /// <c>RiskModelOptions.NumFeatures</c>. TimeGAN takes its width from the data
    /// (<c>Fit</c> sets it from <c>data.Columns</c>), so a configured feature count had no reader;
    /// and the <c>new</c> made <c>options.NumFeatures</c> return 5 while
    /// <c>((RiskModelOptions&lt;T&gt;)options).NumFeatures</c> returned 10 for the same object.
    /// </para>
    /// <para>
    /// <b>One of the 21 was this scan's own false positive.</b> The pass-through that lets a
    /// computed property carry consumption to what it derives from was restricted to property
    /// GETTERS, so a helper METHOD did not carry it: SpeechEmotionRecognizer reads its labels
    /// through <c>_options.GetEffectiveEmotionLabels()</c> and <c>EmotionLabels</c> was reported
    /// unread while changing it demonstrably changes the model's <c>ClassLabels</c>. Extending the
    /// edge to methods needed <see cref="BulkReaders"/> in the same change: <c>ToString</c>,
    /// <c>Equals</c>, <c>GetHashCode</c>, <c>Clone</c> and <c>Validate</c> read every property
    /// without consuming any, and one of them being called from outside would otherwise have
    /// marked an entire class consumed. The count moved 21 -> 20, not 21 -> 3, which is the
    /// evidence that it did.
    /// </para>
    /// <para>
    /// 20 -> 3. What is left is not a backlog of wirings but three properties that each need a
    /// subsystem built: <c>TabNetOptions.EnablePreTraining</c> and <c>PreTrainingMaskingRatio</c>
    /// (TabNet's self-supervised stage needs a DECODER, which this implementation does not have --
    /// encoder, attentive transformers and a single output layer are all that exist), and
    /// <c>SpikingNeuralNetworkOptions.StdpWindow</c> (the unsupervised pair-based STDP rule it
    /// bounds lives in <c>CalculateSTDPWeightChange</c>, which is never called from anywhere).
    /// </para>
    /// <para>
    /// <b>StdpWindow was attempted and backed out, and what stopped it is worth recording.</b> A
    /// <c>PretrainStdp</c> entry point is straightforward to write -- extract the simulation loop
    /// out of <c>Train</c>, present unlabelled stimuli, pair each layer's spike train with its
    /// predecessor's and apply the existing rule. What is NOT straightforward is where to write
    /// the result. The supervised path addresses a layer's weights as
    /// <c>pre * postSize + post</c> into the flat vector from <c>GetParameters</c>. A
    /// <c>SpikingLayer</c> stores its weights in that order, but follows them with the bias, and
    /// ends the vector with the neurons' state (membrane potential, refractory countdown and spikes),
    /// so running a simulation moves the vector with no weight update applied at all.
    /// </para>
    /// <para>
    /// The unblock is therefore not the rule but the addressing: <c>SpikingLayer</c> needs to
    /// expose which span of its parameter vector is synaptic weight (or accept a weight delta
    /// directly).
    /// </para>
    /// <para>
    /// Wired: <c>AudioVisualEventLocalization.LearningRate</c> and
    /// <c>LiquidStateMachine.ReadoutLearningRate</c> (both optimizers were built BARE);
    /// <c>Finch.MinLearningRate</c> (<c>GradientBasedOptimizerOptions</c> already declares a
    /// MinLearningRate that OptimizerBase clamps against); <c>Mambular.DeltaMin</c>/<c>DeltaMax</c>;
    /// <c>Concerto.ImagesPerPointCloud</c>.
    /// </para>
    /// <para>
    /// Deleted, each with the missing mechanism named at the declaration site: <c>Whisper</c>
    /// WordTimestamps (duplicate of the shared <c>ReturnTimestamps</c>; word-level granularity has
    /// no shape to be returned in), <c>CLAPModel</c> DropoutRate (TransformerEncoderLayer has no
    /// dropout stage -- same reason as FTTransformer's and SAINT's), <c>CopulaSynth</c> all three
    /// (its generator reads nothing off its options but Seed, and there is no KDE),
    /// <c>TabNet.CategoricalEmbeddingDimension</c>, <c>NODE</c> FeatureSelectionDimension and
    /// MLPHiddenDimensions, <c>GANDALF</c> UseFeatureGating and UseResidualGating (both offer to
    /// switch off the mechanism the architecture is named for), and
    /// <c>Matryoshka.MaxEmbeddingDimension</c>.
    /// </para>
    /// <para>
    /// <b>Two latent defects surfaced by doing this, neither of them an unread property.</b>
    /// <c>MatryoshkaEmbeddingOptions</c> assigned 1536 to <c>MaxEmbeddingDimension</c>, which
    /// nothing read, and left the inherited <c>EmbeddingDimension</c> at its 768 default -- and the
    /// model handed the RAW nullable parameter to its base while separately defaulting it, so with
    /// no options supplied the base built a <c>TransformerEmbeddingOptions</c> and the derived
    /// class a <c>MatryoshkaEmbeddingOptions</c>: two objects, and the one that sizes every layer
    /// was the base's. A model documented and tested as 1536 wide was built 768 wide, and three
    /// <c>MatryoshkaEmbeddingTests</c> had been failing on exactly that. Both are fixed; the tests
    /// pass.
    /// </para>
    /// </remarks>
    private const int UnreadBaseline = 3;

    /// <summary>
    /// Zero. A ratchet with headroom is a ratchet that drifts; the constructor ratchets carry
    /// slack only because their counts are in the hundreds and move in bulk. This one is small
    /// enough to be exact, so any movement in either direction should be recorded deliberately.
    /// </summary>
    private const int Slack = 0;

    private readonly ITestOutputHelper _output;

    public UnreadOptionsRatchetTests(ITestOutputHelper output) => _output = output;

    /// <summary>
    /// Property names that are read by infrastructure rather than by a model, or whose getter is
    /// invoked reflectively, so an IL scan cannot see the call.
    /// </summary>
    private static readonly HashSet<string> ReflectivelyUsed = new(StringComparer.Ordinal)
    {
        // Serialization, cloning and the AutoML search space reach these by name.
        "Seed",
        "RandomSeed",
        "Item",
    };

    /// <summary>
    /// Members of an options class that read every property they can reach without any of it
    /// being consumed, so they must not pass consumption on to what they read.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The copy constructor is excluded structurally (constructors never propagate). These are
    /// the ones that are ordinary methods and would otherwise mark the entire class consumed the
    /// moment anything outside called one of them: <c>Validate</c> range-checks every property,
    /// <c>Clone</c>/<c>DeepCopy</c> copy every property, and the three <c>object</c> overrides
    /// touch every property to build a string, a comparison or a hash.
    /// </para>
    /// <para>
    /// Getting this list wrong deflates the count rather than inflating it, which is the failure
    /// mode this whole guard exists to prevent -- a scan that says "nothing is unread" because it
    /// followed one <c>ToString</c> is indistinguishable from a scan that found nothing wrong.
    /// </para>
    /// </remarks>
    private static readonly HashSet<string> BulkReaders = new(StringComparer.Ordinal)
    {
        "Validate",
        "Clone",
        "DeepCopy",
        "ToString",
        "Equals",
        "GetHashCode",
    };

    [Fact(Timeout = 600000)]
    public async Task OptionsPropertiesAreRead_DoesNotRegress()
    {
        await Task.Yield();

        var assembly = typeof(ModelOptions).Assembly;
        var optionsTypes = assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && IsOptionsType(t))
            .ToList();

        // Keyed by (declaring type definition, property name) rather than by metadata token.
        //
        // The token version was silently blind to every GENERIC options class. A call to a member
        // of a constructed generic type -- `_options.EmbeddingDimension` where `_options` is
        // `CTGANOptions<T>` -- emits a MemberRef token, never the MethodDef token of the generic
        // definition's getter, so the two integers could not match however many times the model
        // read the property. CTGANGenerator reads EmbeddingDimension nine times and the ratchet
        // called it unread. Since the tabular and synthetic-data options classes are all generic,
        // they appeared ~100% unread, which is how this test once reported 517.
        //
        // Resolving each call site to its declaring type DEFINITION and comparing on names is
        // immune to that: MethodDef, MemberRef and MethodSpec all normalise to the same key.
        var getters = new Dictionary<(string Type, string Name), PropertyInfo>();
        foreach (var type in optionsTypes)
        {
            foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly))
            {
                if (property.GetIndexParameters().Length > 0) continue;
                if (ReflectivelyUsed.Contains(property.Name)) continue;

                var getter = property.GetGetMethod();
                if (getter == null) continue;

                var declaring = property.DeclaringType;
                if (declaring == null) continue;
                if (declaring.IsGenericType) declaring = declaring.GetGenericTypeDefinition();

                getters[(declaring.FullName ?? declaring.Name, property.Name)] = property;
            }
        }

        var called = ScanCalledGetters(assembly, out int unresolvedTokens, out int totalTokens);

        // The defect this test just recovered from was silent blindness, so a scan that cannot
        // resolve a meaningful share of its call sites must fail rather than under-report. A few
        // failures are expected and harmless (tokens from types that fail to load).
        Assert.True(
            totalTokens > 0 && unresolvedTokens < totalTokens / 10,
            $"{unresolvedTokens} of {totalTokens} call tokens could not be resolved. Above a tenth "
                + "the scan is guessing, and an unread property would go unreported the way every "
                + "generic options class did before the token comparison was replaced.");

        var unread = getters
            .Where(pair => !called.Contains(pair.Key))
            .Select(pair => pair.Value)
            .ToList();

        int count = unread.Count;

        var byType = unread
            .GroupBy(p => p.DeclaringType?.Name ?? "?")
            .OrderByDescending(g => g.Count())
            .ThenBy(g => g.Key, StringComparer.Ordinal)
            .ToList();

        _output.WriteLine($"Options property getters declared: {getters.Count}");
        _output.WriteLine($"Never called from anywhere in {assembly.GetName().Name}: {count}");
        _output.WriteLine(string.Empty);
        // Listed in full rather than truncated. This goes to test output, not to an assertion
        // message, so there is no readability budget to protect -- and a truncated report is
        // exactly what makes the remaining work unactionable: the tail below the cut is invisible,
        // so nobody can tell whether it is one more property or forty.
        _output.WriteLine("Unread, by declaring type:");
        foreach (var group in byType)
        {
            _output.WriteLine($"  {StripArity(group.Key)} ({group.Count()}): "
                + string.Join(", ", group.Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal)));
        }

        Assert.True(count <= UnreadBaseline + Slack,
            $"Unread options properties rose from {UnreadBaseline} to {count}. "
            + "A declared property that nothing reads advertises configurability that does not "
            + "exist -- either wire it into the model or delete it. If this run instead shows a "
            + $"DROP, lower the UnreadBaseline constant to {count} so the progress is recorded in "
            + "the diff rather than silently absorbed.");

        Assert.True(count >= UnreadBaseline - Slack,
            $"Unread options properties fell from {UnreadBaseline} to {count}. That is the goal -- "
            + $"now lower the UnreadBaseline constant to {count}.");
    }

    /// <summary>
    /// Collects the metadata token of every method targeted by a call/callvirt instruction
    /// anywhere in the assembly.
    /// </summary>
    /// <param name="assembly">The product assembly.</param>
    /// <returns>The set of called method tokens.</returns>
    /// <remarks>
    /// <para>
    /// This once compared raw tokens, on the reasoning that resolving them needs the declaring
    /// type's generic arguments and throws without them. That was exactly backwards: a raw
    /// comparison is not immune to generics, it is BLIND to them. A call to a member of a
    /// constructed generic type emits a MemberRef token, which never equals the MethodDef token of
    /// the generic definition's getter, so every generic options class read as wholly unconsumed.
    /// </para>
    /// <para>
    /// Each token is now resolved with the declaring method's generic context supplied, then
    /// normalised to its generic type DEFINITION and recorded by (type, name) — the key MethodDef,
    /// MemberRef and MethodSpec all agree on. Tokens that still fail to resolve are COUNTED and
    /// reported to the caller, because the failure mode being repaired here was a scan that
    /// quietly answered "no" when it meant "I could not tell".
    /// </para>
    /// </remarks>
    private static HashSet<(string Type, string Name)> ScanCalledGetters(
        Assembly assembly, out int unresolved, out int total)
    {
        var (single, multi) = BuildOpCodeTables();
        var called = new HashSet<(string Type, string Name)>();

        // computed options property -> the options properties its getter reads
        var derivedFrom = new Dictionary<(string Type, string Name),
            HashSet<(string Type, string Name)>>();
        // Resolution cache. Deliberately NOT a skip-set: the same getter token is reached from
        // many call sites, and what matters is what the CALLER is (a model, or a computed property
        // inside an options class). Skipping a token after the first sighting silently discards
        // every later call site -- which is exactly how this scan once under-reported by 83.
        var resolvedTokens = new Dictionary<(int Module, int Token), (string Type, string Name)?>();
        unresolved = 0;
        total = 0;

        foreach (var type in assembly.GetTypes())
        {
            // An options class reading its OWN properties proves nothing about whether a model
            // reads them, and the copy constructor every one of these classes carries reads every
            // property it declares -- `TeacherMomentum = other.TeacherMomentum;` is a real getter
            // call in IL. Counting those made the whole hierarchy look consumed: ConcertoOptions'
            // seven never-read properties were invisible purely because it has a copy
            // constructor, while MatryoshkaEmbeddingOptions.MaxEmbeddingDimension was caught only
            // because that class has none. Validate() has the same effect on a smaller scale.
            //
            // Skipping the hierarchy asks the question that matters: does anything OUTSIDE the
            // options classes consume this value?
            // Options types are not scanned for direct reads -- see above -- but their property
            // GETTERS are collected separately, so a computed property can pass consumption on to
            // the properties it derives from.
            bool isOptions = IsOptionsType(type);

            IEnumerable<MethodBase> methods;
            try
            {
                methods = type
                    .GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance
                        | BindingFlags.Static | BindingFlags.DeclaredOnly)
                    .Cast<MethodBase>()
                    .Concat(type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic
                        | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly));
            }
            catch
            {
                continue;
            }

            foreach (var method in methods)
            {
                byte[]? il;
                try
                {
                    il = method.GetMethodBody()?.GetILAsByteArray();
                }
                catch
                {
                    continue;
                }

                if (il == null) continue;

                // Resolution needs the generic context of the method the IL belongs to, which is
                // the argument the old raw-token comparison was written to avoid needing.
                Type[]? typeArgs = null;
                Type[]? methodArgs = null;
                try
                {
                    typeArgs = method.DeclaringType?.IsGenericType == true
                        ? method.DeclaringType.GetGenericArguments()
                        : null;
                    methodArgs = method.IsGenericMethodDefinition ? method.GetGenericArguments() : null;
                }
                catch
                {
                    // leave both null; resolution will simply fail and be counted
                }

                var tokens = new HashSet<int>();
                Walk(il, single, multi, tokens);

                foreach (int token in tokens)
                {
                    // Successes are deduplicated: the same token recurs at thousands of call sites
                    // and resolves to the same member every time. FAILURES deliberately are not --
                    // the same token can fail under one method's generic context and resolve under
                    // another's, and skipping the retry would reproduce exactly the silent "no"
                    // this scan is being repaired for.
                    var key = (method.Module.MetadataToken, token);
                    if (!resolvedTokens.TryGetValue(key, out var cached))
                    {
                        total++;
                        MethodBase? target = null;
                        try
                        {
                            target = method.Module.ResolveMethod(token, typeArgs, methodArgs);
                        }
                        catch
                        {
                            target = null;
                        }

                        if (target?.DeclaringType == null)
                        {
                            unresolved++;
                            cached = null;
                        }
                        else
                        {
                            var declaringType = target.DeclaringType;
                            if (declaringType.IsGenericType)
                            {
                                declaringType = declaringType.GetGenericTypeDefinition();
                            }

                            cached = (declaringType.FullName ?? declaringType.Name,
                                target.Name.StartsWith("get_", StringComparison.Ordinal)
                                    ? target.Name.Substring(4)
                                    : target.Name);
                        }

                        resolvedTokens[key] = cached;
                    }

                    if (cached == null) continue;

                    // Property getters are named get_X; store the property name so the key matches
                    // the one built from PropertyInfo on the other side.
                    var targetKey = cached.Value;
                    if (isOptions)
                    {
                        // A member that a MODEL can call propagates what it reads; a member that
                        // reads everything without consuming anything does not. Constructors (the
                        // copy constructor assigns every property) and Validate() (it range-checks
                        // every property) are the second kind, and counting them made the whole
                        // hierarchy look consumed.
                        //
                        // Both computed property getters AND ordinary helper methods are the first
                        // kind. Restricting this to getters was a blind spot with the same shape as
                        // the generic-token bug: SpeechEmotionRecognizer reads its labels through
                        // `_options.GetEffectiveEmotionLabels()`, which applies the documented null
                        // fallback, and EmotionLabels was reported unread while changing it
                        // demonstrably changes the model's ClassLabels.
                        if (method is not ConstructorInfo
                            && !BulkReaders.Contains(method.Name)
                            && method.DeclaringType != null)
                        {
                            var ownerType = method.DeclaringType.IsGenericType
                                ? method.DeclaringType.GetGenericTypeDefinition()
                                : method.DeclaringType;
                            bool isGetter = method.IsSpecialName
                                && method.Name.StartsWith("get_", StringComparison.Ordinal);
                            var ownerKey = (ownerType.FullName ?? ownerType.Name,
                                isGetter ? method.Name.Substring(4) : method.Name);
                            if (!derivedFrom.TryGetValue(ownerKey, out var set))
                            {
                                set = new HashSet<(string Type, string Name)>();
                                derivedFrom[ownerKey] = set;
                            }

                            set.Add(targetKey);
                        }

                        continue;
                    }

                    called.Add(targetKey);
                }
            }
        }

        // A read through an interface the options class implements is a read of the class's
        // implementing member. The IL names the INTERFACE's getter (`settings.ImageSize` on an
        // ISam2Settings emits a callvirt to ISam2Settings.get_ImageSize), so without this map
        // every option a model consumes through such an interface reported unread: 125 of the
        // SAM 2 family's, which Sam2Runtime reads through ISam2Settings.
        foreach (var type in assembly.GetTypes())
        {
            if (!IsOptionsType(type) || type.IsInterface) continue;
            Type[] interfaces;
            try { interfaces = type.GetInterfaces(); }
            catch { continue; }
            foreach (var contract in interfaces)
            {
                InterfaceMapping map;
                try { map = type.GetInterfaceMap(contract); }
                catch { continue; }
                var contractDefinition = contract.IsGenericType ? contract.GetGenericTypeDefinition() : contract;
                for (int i = 0; i < map.InterfaceMethods.Length; i++)
                {
                    var interfaceMethod = map.InterfaceMethods[i];
                    var interfaceKey = (contractDefinition.FullName ?? contractDefinition.Name,
                        interfaceMethod.Name.StartsWith("get_", StringComparison.Ordinal)
                            ? interfaceMethod.Name.Substring(4)
                            : interfaceMethod.Name);
                    if (!called.Contains(interfaceKey)) continue;
                    var implementation = map.TargetMethods[i];
                    var owner = implementation.DeclaringType;
                    if (owner == null) continue;
                    if (owner.IsGenericType) owner = owner.GetGenericTypeDefinition();
                    // Keyed exactly as the scan keys an options member: a getter by its property
                    // name, anything else (an explicit implementation) by its method name, so the
                    // walk below reaches what an explicit implementation reads.
                    called.Add((owner.FullName ?? owner.Name,
                        implementation.IsSpecialName && implementation.Name.StartsWith("get_", StringComparison.Ordinal)
                            ? implementation.Name.Substring(4)
                            : implementation.Name));
                }
            }
        }

        // A computed property that is read from outside consumes whatever its getter reads, so
        // walk those edges transitively. `FeedForwardDimension` being read is what makes
        // `FeedForwardMultiplier` read; without this the multiplier reports as unread while
        // changing it demonstrably changes the model.
        var queue = new Queue<(string Type, string Name)>(called);
        while (queue.Count > 0)
        {
            var current = queue.Dequeue();
            if (!derivedFrom.TryGetValue(current, out var sources)) continue;

            foreach (var source in sources)
            {
                if (called.Add(source)) queue.Enqueue(source);
            }
        }

        return called;
    }

    /// <summary>
    /// Decodes one method body, stepping over each operand by its declared size.
    /// </summary>
    /// <param name="il">The method's IL.</param>
    /// <param name="single">Single-byte opcodes.</param>
    /// <param name="multi">Two-byte (0xFE-prefixed) opcodes.</param>
    /// <param name="called">Set collecting every called method token.</param>
    /// <remarks>
    /// <para>
    /// A naive scan for the call/callvirt opcode BYTES would also match those values occurring
    /// inside an operand, marking properties as read that never are -- an undercount, which is the
    /// failure mode this whole issue keeps repeating. Stepping the instruction stream properly is
    /// the only way the answer means anything.
    /// </para>
    /// </remarks>
    private static void Walk(
        byte[] il,
        IReadOnlyDictionary<byte, System.Reflection.Emit.OpCode> single,
        IReadOnlyDictionary<byte, System.Reflection.Emit.OpCode> multi,
        HashSet<int> called)
    {
        int i = 0;
        while (i < il.Length)
        {
            System.Reflection.Emit.OpCode opCode;

            if (il[i] == 0xFE)
            {
                if (i + 1 >= il.Length || !multi.TryGetValue(il[i + 1], out opCode)) return;
                i += 2;
            }
            else
            {
                if (!single.TryGetValue(il[i], out opCode)) return;
                i += 1;
            }

            int operandSize;
            switch (opCode.OperandType)
            {
                case System.Reflection.Emit.OperandType.InlineNone:
                    operandSize = 0;
                    break;
                case System.Reflection.Emit.OperandType.ShortInlineBrTarget:
                case System.Reflection.Emit.OperandType.ShortInlineI:
                case System.Reflection.Emit.OperandType.ShortInlineVar:
                    operandSize = 1;
                    break;
                case System.Reflection.Emit.OperandType.InlineVar:
                    operandSize = 2;
                    break;
                case System.Reflection.Emit.OperandType.InlineI8:
                case System.Reflection.Emit.OperandType.InlineR:
                    operandSize = 8;
                    break;
                case System.Reflection.Emit.OperandType.InlineSwitch:
                    if (i + 4 > il.Length) return;
                    operandSize = 4 + (4 * BitConverter.ToInt32(il, i));
                    break;
                default:
                    operandSize = 4;
                    break;
            }

            if (i + operandSize > il.Length) return;

            bool isCall = opCode.OperandType == System.Reflection.Emit.OperandType.InlineMethod;
            if (isCall && operandSize == 4)
            {
                called.Add(BitConverter.ToInt32(il, i));
            }

            i += operandSize;
        }
    }

    /// <summary>Builds the opcode lookup tables used to step the instruction stream.</summary>
    /// <returns>The single-byte and 0xFE-prefixed opcode tables.</returns>
    private static (Dictionary<byte, System.Reflection.Emit.OpCode> Single,
        Dictionary<byte, System.Reflection.Emit.OpCode> Multi) BuildOpCodeTables()
    {
        var single = new Dictionary<byte, System.Reflection.Emit.OpCode>();
        var multi = new Dictionary<byte, System.Reflection.Emit.OpCode>();

        foreach (var field in typeof(System.Reflection.Emit.OpCodes)
            .GetFields(BindingFlags.Public | BindingFlags.Static))
        {
            if (field.GetValue(null) is not System.Reflection.Emit.OpCode opCode) continue;

            if (opCode.Size == 1)
            {
                single[(byte)(opCode.Value & 0xFF)] = opCode;
            }
            else
            {
                multi[(byte)(opCode.Value & 0xFF)] = opCode;
            }
        }

        return (single, multi);
    }

    /// <summary>
    /// Restricted to the MODEL HYPERPARAMETER options, which are the only ones carrying the
    /// contract this ratchet enforces.
    /// </summary>
    /// <param name="type">A candidate type.</param>
    /// <returns>True when the type is a model hyperparameter options class.</returns>
    /// <remarks>
    /// <para>
    /// <see cref="ModelHyperparameterOptions"/> documents the rule in its own summary: "Every
    /// property here must be read by the model that owns it." Nothing else in the codebase makes
    /// that promise.
    /// </para>
    /// <para>
    /// Widening this to every type whose name ends in "Options" measures something else entirely
    /// and reports around 6,665 properties as unread. Infrastructure configuration --
    /// ReportOptions, RLTrainingOptions, AiModelResultOptions -- is a PUBLIC API surface consumed
    /// by AiDotNet.Serving, AiDotNet.Dashboard and user code, none of which is in the assembly
    /// being scanned, so an absent call proves nothing there. Counting those would make the
    /// ratchet a number that cannot be driven to zero and does not describe a defect.
    /// </para>
    /// </remarks>
    private static bool IsOptionsType(Type type)
        => typeof(ModelHyperparameterOptions).IsAssignableFrom(type);

    private static string StripArity(string typeName)
    {
        int tick = typeName.IndexOf('`');
        return tick < 0 ? typeName : typeName.Substring(0, tick);
    }
}

/// <summary>
/// The architecture type in a vision-language model's metadata: what the model builds itself when it uses its own layers,
/// and the configured option when the caller supplies the layers or an ONNX graph.
/// </summary>
public sealed class ReportedArchitectureTypeTests
{
    /// <summary>One model for every type that the models write themselves.</summary>
    public static IEnumerable<object[]> Models() => new[]
    {
        new object[] { typeof(BLIP3<double>), nameof(GenerativeArchitectureType.QFormerBridge) },
        new object[] { typeof(CoCa<double>), nameof(GenerativeArchitectureType.EncoderDecoder) },
        new object[] { typeof(Emu2<double>), nameof(GenerativeArchitectureType.UnifiedGeneration) },
        new object[] { typeof(KOSMOS1<double>), nameof(GenerativeArchitectureType.CausalMultimodal) },
        new object[] { typeof(Qwen3VL<double>), nameof(InstructionTunedArchitectureType.CrossAttentionResampler) },
        new object[] { typeof(Fuyu<double>), nameof(InstructionTunedArchitectureType.DirectPatch) },
        new object[] { typeof(AquilaVL<double>), nameof(InstructionTunedArchitectureType.MLPProjection) },
        new object[] { typeof(MiniGPT4<double>), nameof(InstructionTunedArchitectureType.QFormerProjection) },
        new object[] { typeof(MPLUGOwl3<double>), nameof(InstructionTunedArchitectureType.VisualAbstractor) },
        new object[] { typeof(CogVLM<double>), nameof(InstructionTunedArchitectureType.VisualExpert) },
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void BuiltInLayers_ReportWhatIsBuilt(Type model, string builtIn)
    {
        Assert.Equal(builtIn, Reported(model, NewOptions(model)));

        var options = NewOptions(model);
        Configure(options, builtIn);
        Assert.Equal(builtIn, Reported(model, options));
    }

    /// <summary>KOSMOS-1 refuses layers from the caller.</summary>
    public static IEnumerable<object[]> ModelsThatTakeLayers() => Models().Where(row => (Type)row[0] != typeof(KOSMOS1<double>));

    [Theory]
    [MemberData(nameof(ModelsThatTakeLayers))]
    public void CallerLayers_ReportTheConfiguredType(Type model, string builtIn)
    {
        Assert.Equal(builtIn, Reported(model, NewOptions(model), layers: OwnLayers()));

        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        Assert.Equal(configured, Reported(model, options, layers: OwnLayers()));
    }

    /// <summary>The models that read a three-stream architecture, whose layers are not in <c>Architecture.Layers</c>.</summary>
    public static IEnumerable<object[]> ModelsThatTakeThreeStreams() => new[]
    {
        new object[] { typeof(BLIP3<double>), nameof(GenerativeArchitectureType.QFormerBridge) },
        new object[] { typeof(Emu2<double>), nameof(GenerativeArchitectureType.UnifiedGeneration) },
        new object[] { typeof(MiniGPT4<double>), nameof(InstructionTunedArchitectureType.QFormerProjection) },
        new object[] { typeof(MiniGPTv2<double>), nameof(InstructionTunedArchitectureType.QFormerProjection) },
        new object[] { typeof(MPLUGOwl3<double>), nameof(InstructionTunedArchitectureType.VisualAbstractor) },
        new object[] { typeof(Qwen3VL<double>), nameof(InstructionTunedArchitectureType.CrossAttentionResampler) },
    };

    [Theory]
    [MemberData(nameof(ModelsThatTakeThreeStreams))]
    public void CallerStreams_ReportTheConfiguredType(Type model, string builtIn)
    {
        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        Assert.Equal(configured, Reported(model, options, streams: true));
    }

    /// <summary>CoCa does not read the streams: it builds its own layers beside them.</summary>
    [Fact]
    public void StreamsTheModelDoesNotRead_LeaveTheBuiltInType()
    {
        var options = NewOptions(typeof(CoCa<double>));
        string builtIn = nameof(GenerativeArchitectureType.EncoderDecoder);
        Configure(options, builtIn);
        Assert.Equal(builtIn, Reported(typeof(CoCa<double>), options, streams: true));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void OnnxGraph_ReportsTheConfiguredType(Type model, string builtIn)
    {
        using var graphs = new OnnxVisionLanguageFixture();
        string path = graphs.WriteEncoder(OnnxVisionLanguageFixture.EncoderKind.Image, embedding: 16, image: 28);
        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        Assert.Equal(configured, Reported(model, options, onnxPath: path));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void CopiedOptions_KeepTheConfiguredType(Type model, string builtIn)
    {
        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        object copy = Activator.CreateInstance(options.GetType(), options)!;
        Assert.Equal(configured, Configured((GenerativeVLMOptions)copy));
    }

    private static List<ILayer<double>> OwnLayers() => new() { new DenseLayer<double>(16), new DenseLayer<double>(16) };

    private static string Configured(GenerativeVLMOptions options) => options is InstructionTunedVLMOptions tuned
        ? tuned.InstructionArchitectureType.ToString()
        : options.ArchitectureType.ToString();

    /// <summary>Sets another type than the one the model builds, and returns it.</summary>
    private static string Configure(GenerativeVLMOptions options, string builtIn)
    {
        if (options is InstructionTunedVLMOptions tuned)
            tuned.InstructionArchitectureType = Enum.GetValues(typeof(InstructionTunedArchitectureType))
                .Cast<InstructionTunedArchitectureType>().First(type => type.ToString() != builtIn);
        else
            options.ArchitectureType = Enum.GetValues(typeof(GenerativeArchitectureType))
                .Cast<GenerativeArchitectureType>().First(type => type.ToString() != builtIn);
        return Configured(options);
    }

    private static System.Reflection.ConstructorInfo Constructor(Type model, bool onnx) => model.GetConstructors()
        .Single(c => c.GetParameters().Any(p => p.ParameterType == typeof(string)) == onnx
            && c.GetParameters().Any(p => typeof(GenerativeVLMOptions).IsAssignableFrom(p.ParameterType)));

    private static GenerativeVLMOptions NewOptions(Type model)
    {
        var type = Constructor(model, onnx: false).GetParameters()
            .Single(p => typeof(GenerativeVLMOptions).IsAssignableFrom(p.ParameterType)).ParameterType;
        var options = (GenerativeVLMOptions)Activator.CreateInstance(type)!;
        options.ImageSize = 28;
        options.VisionDim = 24;
        options.DecoderDim = 16;
        options.NumVisionLayers = 1;
        options.NumDecoderLayers = 2;
        options.NumHeads = 2;
        options.VocabSize = 64;
        options.MaxSequenceLength = 16;
        options.DropoutRate = 0;
        if (options is KosmosOptions kosmos)
        {
            kosmos.VisionHeads = 2;
            kosmos.NumImageTokens = 2;
            kosmos.DecoderFeedForwardDim = 32;
        }
        return options;
    }

    private static string Reported(Type model, GenerativeVLMOptions options, List<ILayer<double>>? layers = null, string? onnxPath = null,
        bool streams = false)
    {
        var architecture = streams
            ? new TripleStreamArchitecture<double>(OwnLayers(), OwnLayers(), OwnLayers(), inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 16)
            : new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 16, layers: layers);
        var constructor = Constructor(model, onnxPath is not null);
        var arguments = constructor.GetParameters().Select(p =>
            p.ParameterType == typeof(string) ? onnxPath
            : p.ParameterType.IsInstanceOfType(options) ? options
            : p.ParameterType.IsInstanceOfType(architecture) ? architecture
            : p.HasDefaultValue ? p.DefaultValue : null).ToArray();
        var built = (NeuralNetworkBase<double>)constructor.Invoke(arguments);
        using (built)
            return (string)built.GetModelMetadata().AdditionalInfo[options is InstructionTunedVLMOptions ? "InstructionType" : "GenerativeType"];
    }
}

/// <summary>The gradient limit of a model's options reaches every network the model builds, also through a copy.</summary>
public sealed class ConfiguredGradientLimitTests
{
    private static readonly NeuralNetworkArchitecture<double> Shape = new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1);

    private static double StepNorm(NeuralNetworkBase<double> network) => network.StepMaxGradNorm(network.ResolveTrainingOptimizer());

    [Fact]
    public void MultiFidelity_LimitsThePretrainingToo()
    {
        using var set = Create(new MultiFidelityPINNOptions { NumCollocationPoints = 20, MaxGradNorm = 0.1 });
        Assert.Equal(0.1, StepNorm(set));
        Assert.Equal(0.1, StepNorm(set.LowFidelityNetwork));

        // An untouched default must not count as chosen: a chosen one overrules an optimizer that clips more loosely.
        using var unset = Create(new MultiFidelityPINNOptions { NumCollocationPoints = 20 });
        Assert.False(((NeuralNetworkOptions)unset.LowFidelityNetwork.GetOptions()).MaxGradNormWasSet);

        static MultiFidelityPINN<double> Create(MultiFidelityPINNOptions options)
            => new(Shape, new HeatEquation<double>(0.1), Array.Empty<IBoundaryCondition<double>>(), options: options);
    }

    [Fact]
    public void DomainDecomposition_LimitsEverySubdomain()
    {
        using var set = Create(new DomainDecompositionPINNOptions { NumCollocationPointsPerSubdomain = 20, MaxGradNorm = 0.1 });
        Assert.Equal(0.1, StepNorm(set.GetSubdomainNetwork(0)));
        Assert.Equal(0.1, StepNorm(set.GetSubdomainNetwork(1)));

        using var unset = Create(new DomainDecompositionPINNOptions { NumCollocationPointsPerSubdomain = 20 });
        Assert.False(((NeuralNetworkOptions)unset.GetSubdomainNetwork(0).GetOptions()).MaxGradNormWasSet);

        static DomainDecompositionPINN<double> Create(DomainDecompositionPINNOptions options)
            => new(Shape, new HeatEquation<double>(0.1), Array.Empty<IBoundaryCondition<double>>(),
                new List<SubdomainDefinition<double>>
                {
                    new(new[] { 0.0, 0.0 }, new[] { 0.5, 1.0 }),
                    new(new[] { 0.5, 0.0 }, new[] { 1.0, 1.0 }),
                },
                options: options);
    }

    [Fact]
    public void Hamiltonian_KeepsTheLimitOfCopiedOptions()
    {
        var copy = new HamiltonianNeuralNetworkOptions(new HamiltonianNeuralNetworkOptions { MaxGradNorm = 0.5 });
        using var network = new HamiltonianNeuralNetwork<double>(Shape, stateDim: 2, options: copy);
        Assert.Equal(0.5, StepNorm(network));
        Assert.False(new HamiltonianNeuralNetworkOptions(new HamiltonianNeuralNetworkOptions()).MaxGradNormWasSet);
    }
}

/// <summary>A GAN trains the networks it owns and has no layers itself, so it has no forward pass of its own to record.</summary>
public sealed class LayerlessForwardTests
{
    [Fact]
    public void ForwardWithMemory_DoesNotReturnTheInputAsTheOutput()
    {
        using var gan = new DCGAN<double>(new DCGANOptions
        {
            LatentSize = 16, ImageChannels = 1, ImageHeight = 8, ImageWidth = 8, GeneratorChannels = 8, DiscriminatorChannels = 8,
        });
        var noise = new Tensor<double>(new[] { 1, 16 });
        Assert.True(gan.SupportsTraining);
        Assert.Contains("the networks it owns", Assert.Throws<InvalidOperationException>(() => gan.ForwardWithMemory(noise)).Message);
        Assert.Throws<InvalidOperationException>(() => gan.ForwardWithMemory(noise, new Dictionary<string, Tensor<double>>()));
    }
}

/// <summary>
/// SAC's targets follow every update by default, and follow <c>TargetUpdateFrequency</c> once a caller sets it, also
/// in a plain <see cref="TradingAgentOptions{T}"/> and also when it is set to the value it has by default.
/// </summary>
public sealed class SacTargetUpdateIntervalTests
{
    private const int StateSize = 4;

    private static TradingAgentOptions<double> Configure(TradingAgentOptions<double> options, int? interval)
    {
        options.StateSize = StateSize;
        options.ActionSize = 1;
        options.ContinuousActions = true;
        options.Seed = 5;
        options.WarmupSteps = 0;
        options.BatchSize = 4;
        options.HiddenLayers = new[] { 8 };
        options.LearningRate = 0.01;
        if (interval is int updates) options.TargetUpdateFrequency = updates;
        return options;
    }

    private static TradingAgentOptions<double> Plain(int? interval) => Configure(new TradingAgentOptions<double>(), interval);

    private static FinancialSACAgent<double> Agent(TradingAgentOptions<double> options) =>
        new(Arch(StateSize, 2), Arch(StateSize + 1, 1), options);

    private static double[] Target(object agent, string field)
        => ((INeuralNetwork<double>)agent.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)!
            .GetValue(agent)!).GetParameters().ToArray();

    /// <summary>For each of the first six updates, whether it moved the target network.</summary>
    private static bool[] Moves(TradingAgentBase<double> agent, object? sac = null, string field = "_targetValue")
    {
        for (int i = 0; i < 8; i++)
            agent.StoreExperience(State(StateSize, i), new Vector<double>(new[] { i % 2 == 0 ? 0.5 : -0.5 }), 0.1 * i, State(StateSize, i + 1), false);
        var moved = new bool[6];
        double[] before = Target(sac ?? agent, field);
        for (int i = 0; i < moved.Length; i++)
        {
            agent.Train();
            double[] after = Target(sac ?? agent, field);
            moved[i] = !before.SequenceEqual(after);
            before = after;
        }

        return moved;
    }

    private static readonly bool[] Always = { true, true, true, true, true, true };
    private static readonly bool[] EveryThird = { false, false, true, false, false, true };
    private static readonly bool[] Never = new bool[6];

    [Fact]
    public void AnUnsetInterval_MovesTheTargetsOnEveryUpdate()
    {
        using var plain = Agent(Plain(null));
        using var own = Agent(Configure(new FinancialSACAgentOptions<double>(), null));
        Assert.Equal(Always, Moves(plain));
        Assert.Equal(Always, Moves(own));
    }

    [Fact]
    public void ASetInterval_IsApplied()
    {
        using var plain = Agent(Plain(3));
        using var own = Agent(Configure(new FinancialSACAgentOptions<double>(), 3));
        Assert.Equal(EveryThird, Moves(plain));
        Assert.Equal(EveryThird, Moves(own));
    }

    [Fact]
    public void ASetInterval_IsAppliedToTheTargetCritics()
    {
        var options = Configure(new FinancialSACAgentOptions<double> { Variant = SacVariant.AutomaticTemperature }, 3);
        using var agent = Agent(options);
        Assert.Equal(EveryThird, Moves(agent, field: "_targetCritic1"));
    }

    [Fact]
    public void TheDefaultValue_IsAppliedWhenTheCallerSetsIt()
    {
        using var agent = Agent(Plain(new TradingAgentOptions<double>().TargetUpdateFrequency));
        Assert.Equal(Never, Moves(agent));
    }

    [Fact]
    public void FinRL_PassesTheIntervalToSac()
    {
        using var agent = new FinRLAgent<double>(Arch(StateSize, 2), Plain(3), FinRLAlgorithm.SAC, Arch(StateSize + 1, 1));
        object sac = typeof(FinRLAgent<double>).GetField("_innerAgent", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(agent)!;
        Assert.Equal(EveryThird, Moves(agent, sac));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(1000)]
    [InlineData(3)]
    public void ACopy_KnowsWhetherTheIntervalWasSet(int? interval)
    {
        var plain = Plain(interval);
        Assert.Equal(interval.HasValue, plain.TargetUpdateFrequencyIsSet);
        Assert.Equal(interval.HasValue, ((TradingAgentOptions<double>)CloneEngine.CopyConfiguration(plain)).TargetUpdateFrequencyIsSet);

        var own = (FinancialSACAgentOptions<double>)Configure(new FinancialSACAgentOptions<double>(), interval);
        var copy = new FinancialSACAgentOptions<double>(own);
        // SAC's own options state their interval, 1, themselves.
        Assert.True(copy.TargetUpdateFrequencyIsSet);
        Assert.Equal(interval ?? 1, copy.TargetUpdateFrequency);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(1000)]
    [InlineData(3)]
    public void ASavedAgent_KnowsWhetherTheIntervalWasSet(int? interval)
    {
        using var agent = Agent(Plain(interval));
        using var loaded = (FinancialSACAgent<double>)AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<double>(
            typeof(FinancialSACAgent<>), new System.IO.MemoryStream(agent.Serialize()));
        var options = (TradingAgentOptions<double>)loaded.GetOptions();
        Assert.Equal(interval.HasValue, options.TargetUpdateFrequencyIsSet);
        Assert.Equal(interval ?? 1000, options.TargetUpdateFrequency);

        using var existing = Agent(Plain(interval));
        existing.Deserialize(agent.Serialize());
        Assert.Equal(interval.HasValue, ((TradingAgentOptions<double>)existing.GetOptions()).TargetUpdateFrequencyIsSet);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(1000)]
    [InlineData(3)]
    public void AClonedAgent_KeepsItsInterval(int? interval)
    {
        using var agent = Agent(Plain(interval));
        foreach (var copy in new[] { agent.Clone(), agent.DeepCopy() })
        {
            using var clone = (FinancialSACAgent<double>)copy;
            var options = (TradingAgentOptions<double>)clone.GetOptions();
            Assert.Equal(interval.HasValue, options.TargetUpdateFrequencyIsSet);
            Assert.Equal(interval ?? 1000, options.TargetUpdateFrequency);
            Assert.Equal(interval switch { null => Always, 3 => EveryThird, _ => Never }, Moves(clone));
        }
    }

    /// <summary>Files from before the setting was saved hold agents that moved their targets on every update.</summary>
    [Theory]
    [InlineData(1000)]
    [InlineData(3)]
    public void AnAgentSavedBeforeTheIntervalCounted_StillMovesItsTargetsOnEveryUpdate(int interval)
    {
        using var agent = Agent(Plain(interval));
        byte[] saved = agent.Serialize();
        // Under another name of the same length the setting is unknown, and so absent, as in those files.
        byte[] name = System.Text.Encoding.UTF8.GetBytes("TargetUpdateFrequencyIsSet");
        int renamed = 0;
        for (int i = saved.AsSpan().IndexOf(name); i >= 0; i = saved.AsSpan().IndexOf(name), renamed++) saved[i] = (byte)'X';
        Assert.True(renamed > 0, "The file does not name the setting.");
        using var loaded = (FinancialSACAgent<double>)AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<double>(
            typeof(FinancialSACAgent<>), new System.IO.MemoryStream(saved));
        Assert.Equal(interval, ((TradingAgentOptions<double>)loaded.GetOptions()).TargetUpdateFrequency);
        Assert.Equal(Always, Moves(loaded));
    }

    /// <summary>The count of updates ends at the largest int; the schedule goes on.</summary>
    [Fact]
    public void AfterTheLargestCount_TheTargetsStillFollowTheInterval()
    {
        using var agent = Agent(Plain(3));
        typeof(FinancialSACAgent<double>).GetField("_updateCount", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(agent, int.MaxValue - 2);
        // int.MaxValue - 1 is a multiple of 3.
        Assert.Equal(new[] { true, false, false, true, false, false }, Moves(agent));
    }
}

/// <summary>
/// Copying or saving options must not turn a default into the caller's choice. Every options type of the library is
/// checked by comparing all plain fields, so a new option that records whether it was set is covered without a list.
/// </summary>
public sealed class RecordedChoicesTests
{
    private const BindingFlags All = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACopy_KnowsWhichSettingsWereChosen(bool chosen)
        => CheckEveryOptionsType(chosen, options => CloneEngine.CopyConfiguration(options));

    [Fact]
    public void ASavedConstruction_KeepsDefaultsUnchosen()
        => CheckEveryOptionsType(chosen: false, options =>
        {
            using var stream = new System.IO.MemoryStream();
            using var writer = new System.IO.BinaryWriter(stream);
            Method("WriteSavedValue").Invoke(null, new object?[] { writer, options });
            writer.Flush();
            stream.Position = 0;
            using var reader = new System.IO.BinaryReader(stream);
            object? saved = Method("ReadSavedValue").Invoke(null, new object?[] { reader, 0 });
            return Method("RestoreOptions").Invoke(null, new object?[] { saved, options.GetType(), "options" })!;
        });

    [Fact]
    public void ModelState_KeepsDefaultsUnchosen()
        => CheckEveryOptionsType(chosen: false, options =>
        {
            object loaded = Activator.CreateInstance(options.GetType())!;
            using var stream = new System.IO.MemoryStream();
            using var writer = new System.IO.BinaryWriter(stream);
            StateOf(options).WriteAll(writer);
            writer.Flush();
            stream.Position = 0;
            using var reader = new System.IO.BinaryReader(stream);
            StateOf(loaded).ReadAll(reader);
            return loaded;
        });

    /// <summary>Older files hold whose the optimizer's cache was; that says nothing about the loading optimizer.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnOlderFile_DoesNotSayWhoseTheCacheIs(bool saved)
    {
        const string mark = "ModelCacheSuppliedByCaller";
        var options = new AdamOptimizerOptions<double, Matrix<double>, Vector<double>>();
        using var stream = new System.IO.MemoryStream();
        using var writer = new System.IO.BinaryWriter(stream);
        Method("WriteSavedValue").Invoke(null, new object?[] { writer, options });
        writer.Flush();
        stream.Position = 0;
        using var reader = new System.IO.BinaryReader(stream);
        object file = Method("ReadSavedValue").Invoke(null, new object?[] { reader, 0 })!;
        var hidden = (List<KeyValuePair<string, object?>>)file.GetType().GetProperty("Hidden", All)!.GetValue(file)!;
        Assert.DoesNotContain(hidden, setting => setting.Key == mark);
        hidden.Add(new KeyValuePair<string, object?>(mark, saved));

        options.ModelCacheSuppliedByCaller = !saved;
        Assert.True((bool)Method("Matches").Invoke(null, new object?[] { file, options })!);
        var loaded = (AdamOptimizerOptions<double, Matrix<double>, Vector<double>>)Method("RestoreOptions")
            .Invoke(null, new object?[] { file, options.GetType(), "options" })!;
        Assert.False(loaded.ModelCacheSuppliedByCaller);
    }

    /// <summary>A DeepAR file whose network reads other inputs says what to do; the layer that differs is the inner detail.</summary>
    [Fact]
    public void AnOlderDeepARFile_WithOtherInputs_AsksToTrainAgain()
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var made = new AiDotNet.TimeSeries.DeepARConfiguration(0, 4, 1, 0.0,
            AiDotNet.TimeSeries.DeepARLikelihood.Gaussian, DeepARScaleHandling.PaperMean);
        var layers = new List<LayerBase<double>>();
        _ = new AiDotNet.TimeSeries.DeepARNetwork<double>(engine, layers, made);
        var refused = Assert.Throws<System.IO.InvalidDataException>(() =>
            AiDotNet.TimeSeries.DeepARNetwork<double>.FromLayers(engine, made with { Covariates = 1 }, layers));
        Assert.EndsWith("This file was saved by a version with other inputs. Train the model again.", refused.Message);
        Assert.Contains("layer 0", refused.InnerException!.Message);
    }

    private static ModelStateRegistry<double> StateOf(object options)
    {
        var state = new ModelStateRegistry<double>();
        state.DeclareOptions("options", () => options);
        return state;
    }

    private static MethodInfo Method(string name) => typeof(CloneEngine).GetMethod(name, All)!;

    private static void CheckEveryOptionsType(bool chosen, Func<object, object> copy)
    {
        int compared = 0;
        var wrong = new List<string>();
        foreach (var type in OptionsTypes())
        {
            object source;
            try
            {
                source = Activator.CreateInstance(type)!;
            }
            catch (TargetInvocationException)
            {
                continue;
            }

            if (chosen) ChooseEverySetting(source);
            object result;
            try
            {
                result = copy(source);
            }
            catch (Exception ex) when ((ex is TargetInvocationException ? ex.InnerException : ex) is InvalidOperationException or ArgumentException)
            {
                // Some options have to be given a size, or hold what a file cannot, before they can be copied at all.
                continue;
            }

            compared++;
            wrong.AddRange(PlainFields(type)
                .Where(field => !Equals(field.GetValue(source), field.GetValue(result)))
                .Select(field => $"{type.Name}: {field.Name} is {field.GetValue(result) ?? "null"} instead of {field.GetValue(source) ?? "null"}"));
        }

        Assert.True(compared > 1200, $"Only {compared} options types were compared.");
        Assert.True(wrong.Count == 0, $"{wrong.Count} differences:\n{string.Join("\n", wrong.Take(40))}");
    }

    private static void ChooseEverySetting(object options)
    {
        foreach (var property in options.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public))
        {
            if (property.SetMethod is not { IsPublic: true } || property.GetMethod is null || property.GetIndexParameters().Length != 0) continue;
            try
            {
                property.SetValue(options, property.GetValue(options));
            }
            catch (TargetInvocationException)
            {
                // The default of a size that has to be given is not a value its setter takes.
            }
        }
    }

    private static IEnumerable<Type> OptionsTypes()
    {
        foreach (var type in typeof(ModelOptions).Assembly.GetTypes())
        {
            if (type.IsAbstract || !typeof(ModelOptions).IsAssignableFrom(type)) continue;
            Type? closed = type;
            if (type.IsGenericTypeDefinition)
            {
                try
                {
                    closed = type.GetGenericArguments().Length switch
                    {
                        1 => type.MakeGenericType(typeof(double)),
                        3 => type.MakeGenericType(typeof(double), typeof(Matrix<double>), typeof(Vector<double>)),
                        _ => null,
                    };
                }
                catch (ArgumentException)
                {
                    continue;
                }
            }

            if (closed?.GetConstructor(Type.EmptyTypes) is not null) yield return closed;
        }
    }

    /// <summary>All fields with one plain value, except whose the cache is: a copy shares its source's cache.</summary>
    private static IEnumerable<FieldInfo> PlainFields(Type type)
    {
        for (Type? current = type; current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (var field in current.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                var bare = Nullable.GetUnderlyingType(field.FieldType) ?? field.FieldType;
                if ((bare.IsPrimitive || bare.IsEnum || bare == typeof(string) || bare == typeof(decimal))
                    && field.Name.IndexOf("ModelCacheSuppliedByCaller", StringComparison.Ordinal) < 0)
                    yield return field;
            }
        }
    }
}

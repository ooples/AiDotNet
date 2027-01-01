; Unshipped analyzer release
; Diagnostic prefixes remain split by generator until the final generator-refactor PR can
; renumber them atomically: AIDN (shipped rules), ADN00xx (layer state), ADNSHAPE
; (shape contracts), ADNTEST (scaffold correctness), ADNGEN (coverage gaps), and
; ADNCLONE (clone plans).

### New Rules

Rule ID | Category | Severity | Notes
--------|----------|----------|------
AIDN001 | AiDotNet.ModelMetadata | Error | ModelMetadataValidationGenerator, Missing required model metadata attribute
AIDN010 | AiDotNet.ModelMetadata | Error | ModelMetadataValidationGenerator, Missing XML doc summary
AIDN011 | AiDotNet.ModelMetadata | Error | ModelMetadataValidationGenerator, Missing beginner-friendly remarks
AIDN012 | AiDotNet.ModelMetadata | Error | ModelMetadataValidationGenerator, Missing usage example
AIDN020 | AiDotNet.ModelMetadata | Error | ModelMetadataValidationGenerator, Invalid ModelPaper URL
AIDN030 | AiDotNet.Compatibility | Error | CompatibilityMatrixGenerator, Conflicting optimizer requirements across model categories
AIDN031 | AiDotNet.Compatibility | Warning | CompatibilityMatrixGenerator, Compatibility matrix issue
AIDN040 | AiDotNet.TestCoverage | Error | TestScaffoldGenerator, Model has no test coverage
AIDN041 | AiDotNet.TestCoverage | Warning | TestScaffoldGenerator, Model test coverage summary
AIDN042 | AiDotNet.TestCoverage | Warning | TestScaffoldGenerator, Activation function test coverage summary
AIDN043 | AiDotNet.TestCoverage | Warning | TestScaffoldGenerator, Loss function test coverage summary
AIDN044 | AiDotNet.TestCoverage | Warning | TestScaffoldGenerator, Layer test coverage summary
AIDN050 | AiDotNet.ComponentMetadata | Error | ComponentMetadataValidationGenerator, Activation function missing required metadata
AIDN051 | AiDotNet.ComponentMetadata | Error | ComponentMetadataValidationGenerator, Loss function missing required metadata
AIDN052 | AiDotNet.ComponentMetadata | Error | ComponentMetadataValidationGenerator, Layer missing required metadata
AIDN060 | AiDotNet.TypeSafety | Info | HardcodedDoubleFieldGenerator, Hardcoded double field in generic <T> class
AIDN061 | AiDotNet.TypeSafety | Info | HardcodedDoubleFieldGenerator, Hardcoded double[] field in generic <T> class
AIDN062 | AiDotNet.TypeSafety | Info | HardcodedDoubleFieldGenerator, Hardcoded double[,]/double[][] field in generic <T> class
ADN0050 | AiDotNet.Serialization | Error | LayerStateGenerator, Layer with [LayerState] must be partial
ADN0051 | AiDotNet.Serialization | Error | LayerStateGenerator, [LayerState] parameter has no readable backing member
ADN0052 | AiDotNet.Serialization | Error | LayerStateGenerator, [LayerState] parameter type cannot be serialized
ADN0053 | AiDotNet.Serialization | Error | LayerStateGenerator, Required constructor parameter cannot be restored
ADN0054 | AiDotNet.Serialization | Warning | LayerStateGenerator, Hand-written GetMetadata may drift from [LayerState]
ADN0055 | AiDotNet.Serialization | Warning | LayerStateGenerator, [LayerState] layer cannot be registered in the generated factory
ADN0056 | AiDotNet.Serialization | Error | LayerStateGenerator, [LayerState] is only supported on a class deriving from LayerBase
ADN0057 | AiDotNet.Serialization | Info | LayerStateGenerator, Optional constructor parameter is pinned to its default in the generated factory
ADNTEST001 | AiDotNet.TestScaffold | Warning | TestScaffoldGenerator, Float test scaffold rewrite was a no-op
ADNTEST002 | AiDotNet.TestScaffold | Warning | TestScaffoldGenerator, Generated scaffold architecture size disagrees with its InputShape
ADNTEST003 | AiDotNet.TestScaffold | Error | TestScaffoldGenerator, Two models share a simple name with no registered owner
ADNTEST004 | AiDotNet.TestScaffold | Error | TestScaffoldGenerator, A CollisionOwners entry no longer describes a collision
ADNSHAPE001 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Two tensor layouts accept the same rank with different axis names
ADNSHAPE002 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, A tensor layout repeats an axis role
ADNSHAPE003 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Type implements IShapeContract but declares no input layout
ADNSHAPE004 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Layer overrides Forward instead of ForwardTraced and is invisible to graph tracing
ADNSHAPE005 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, LayerProperty rank metadata contradicts TensorLayout
ADNSHAPE006 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Concrete layer declares no shape contract
ADNSHAPE007 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Concrete neural-network model publishes no caller-facing shape manifest
ADNSHAPE008 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Concrete model declares no caller-facing input layout
ADNSHAPE009 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Concrete model declares no caller-facing output layout
ADNSHAPE010 | AiDotNet.Shapes | Error | ShapeDeclarationValidationGenerator, Input preprocessing omits the layer-stack entry layout
ADNPORT001 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Integer-index port does not declare its legal upper bound
ADNPORT002 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Tensor-port contract references a missing member
ADNPORT003 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Duplicate input or output port name
ADNPORT004 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Adjacent sequential layers have incompatible value domains
ADNPORT005 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Model input-shape constraint references a missing member
ADNPORT006 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Type using a generated tensor/model-input contract is not partial
ADNPORT007 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Generated rank-routing or model-input geometry contains impossible values
ADNPORT008 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Tensor-contract member has an incompatible signature
ADNPORT009 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Generated forward contract is ambiguous or uses unsupported parameters
ADNPORT010 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Stable input port identity collides across inherited/local declarations
ADN0058 | AiDotNet.Serialization | Error | CloneAutomationAnalyzer, Clone override duplicates what the base class already does
ADN0059 | AiDotNet.Serialization | Info | CloneAutomationAnalyzer, Model cannot be rebuilt from its own state
ADN0060 | AiDotNet.Serialization | Error | CloneAutomationAnalyzer, Serialization is hand-written instead of declared
ADNPORT011 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Derived/defaulted port or SameShapeAs relationship cannot be resolved
ADNPORT012 | AiDotNet.TensorPorts | Error | TensorPortContractGenerator, Input variants have indistinguishable required external signatures
ADNBUF001 | AiDotNet.ParameterAutomation | Error | TrainableParameterGenerator, Distinct persistent fields declare the same generated buffer identity
ADNGEN001 | AiDotNet.TestScaffold | Warning | TestScaffoldGenerator, Model cannot be auto-generated a test and therefore has NO coverage
ADNGEN002 | AiDotNet.TestCoverage | Error | TestScaffoldGenerator, Untested-model baseline entry is stale
AIDN081 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Layer parameter surfaces are derived by LayerBase and cannot be overridden
AIDN082 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Model parameter surfaces are derived from registered components and cannot be overridden
AIDN085 | AiDotNet.ParameterAutomation | Warning | ParameterAutomationAnalyzer, Model owns weights outside Layers but is not partial, so the generator cannot register them
AIDN086 | AiDotNet.ComponentMetadata | Error | ComponentMetadataValidationGenerator, Layer declares a contradictory gradient contract
AIDN087 | AiDotNet.ParameterAutomation | Warning | ParameterAutomationAnalyzer, ParameterCount compared against zero as a readiness test (Warning while the backlog is non-zero; promote to Error at zero per the ADNSHAPE006/007 ladder)
AIDN088 | AiDotNet.ParameterAutomation | Warning | ParameterAutomationAnalyzer, Numeric state requires an explicit semantic classification
AIDN089 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Numeric state has conflicting semantic classifications
AIDN090 | AiDotNet.ParameterAutomation | Warning | ParameterAutomationAnalyzer, Nullable persistent state requires an explicit availability lifecycle
AIDN091 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Parameter alias target is invalid
AIDN092 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Trainable parameter condition must name one instance Boolean field or readable property
AIDN093 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Bound adaptive parameter axes must name one readable instance Int32 dimension
AIDN094 | AiDotNet.ParameterAutomation | Error | ParameterAutomationAnalyzer, Trainable parameter low-precision backing must name one unique instance Tensor<Half> field
AIDN095 | AiDotNet.ParameterAutomation | Warning | TrainableParameterGenerator, Declared parameter shapes suppressed by a dynamic registration
AIDN096 | AiDotNet.FacadeConfiguration | Warning | FacadeConfigurationValidationGenerator, Configure* method stores a value nothing ever reads
AIDN097 | AiDotNet.FacadeConfiguration | Warning | FacadeConfigurationValidationGenerator, Configured value is only reachable through an accessor nobody calls
AIDN098 | AiDotNet.ParameterAutomation | Warning | TrainableParameterGenerator, Declared parameter axis cannot be proven resolved
AIDN099 | AiDotNet.ParameterAutomation | Warning | TrainableParameterGenerator, [TrainableParameter] on a non-partial class does nothing
AIDN046 | AiDotNet.TestCoverage | Warning | TestScaffoldGenerator, Layer cannot be scaffolded and produces no generated tests
AIDN111 | AiDotNet.ModelMetadata | Info | UnusedArchitectureParameterAnalyzer, Layer factory ignores the architecture it was handed
AIDN077 | AiDotNet.GoldenPattern | Warning | GoldenPatternAnalyzer, Optimizer builds its own random generator instead of drawing from the seeded OptimizerBase.Random
AIDN100 | AiDotNet.ParameterAutomation | Error | ParameterUpdateInPlaceAnalyzer, Trainable parameter reassigned to an Engine result in UpdateParameters
ADNCLONE001 | AiDotNet.ClonePlan | Warning | ClonePlanGenerator, Clone plan records a member name shadowed with an unrelated type
AIDN101 | AiDotNet.Correctness | Warning | TapeDetachmentAnalyzer, Predict inside a custom-loss lambda detaches the gradient (ratchet closed: removed from WarningsNotAsErrors now that SACAgent, ConditionalGAN and WGAN are fixed, so a regression fails the build)
AIDN102 | AiDotNet.PaperFidelity | Error | PaperOptimizerAnalyzer, Every [PaperOptimizer] declaration must cite where the recipe comes from
AIDN103 | AiDotNet.PaperFidelity | Error | PaperOptimizerAnalyzer, Paper optimizer variants must be unique across optimizer kinds
AIDN104 | AiDotNet.PaperFidelity | Error | PaperOptimizerAnalyzer, Declared paper recipe is never used, because the optimizer is still hardcoded
AIDN105 | AiDotNet.PaperFidelity | Error | PaperOptimizerAnalyzer, Citation URL claims to be arXiv but its identifier cannot exist
AIDN106 | AiDotNet.PaperFidelity | Info | PaperOptimizerAnalyzer, Model cites a paper but does not declare the optimizer settings that paper specifies (Info while the backlog is large; promote per the AIDN087 ladder)
AIDN107 | AiDotNet.Design | Warning | TrainOverrideAnalyzer, A model overrides Train instead of declaring its training step
AIDN108 | AiDotNet.Design | Warning | TrainOverrideAnalyzer, Train-override baseline entry no longer overrides
AIDN109 | AiDotNet.ComponentMetadata | Warning | ComponentMetadataValidationGenerator, Component has [ComponentType] but is missing [PipelineStage]
AIDN110 | AiDotNet.ComponentMetadata | Warning | ComponentMetadataValidationGenerator, Component has [PipelineStage] but is missing [ComponentType]
ADNDEF001 | AiDotNet.ModelDefects | Error | ModelDefectClassAnalyzer, Two models implement the same paper
ADNDEF002 | AiDotNet.ModelDefects | Error | ModelDefectClassAnalyzer, Transformer factory yields attention without a residual connection
ADNDEF003 | AiDotNet.ModelDefects | Error | ModelDefectClassAnalyzer, Model reuses another paper's layer factory without declaring it
ADNDEF004 | AiDotNet.ModelDefects | Error | ModelDefectClassAnalyzer, Model defect baseline entry is stale
ADNDEF005 | AiDotNet.ModelDefects | Error | ModelDefectClassAnalyzer, Duplicate-model declaration contradicted by the code
ADNGEN003 | AiDotNet.PaperFidelity | Error | TestScaffoldGenerator, Model has no hand-written paper test
ADNGEN004 | AiDotNet.PaperFidelity | Error | TestScaffoldGenerator, Missing-paper-test baseline entry is stale
ADNGEN005 | AiDotNet.PaperFidelity | Error | TestScaffoldGenerator, Options class with [PaperDefault] cannot be constructed by the generated test
ADNOPT001 | AiDotNet.OptionsFidelity | Error | OptionsFidelityAnalyzer, Options property is never read by the model
ADNOPT002 | AiDotNet.OptionsFidelity | Error | OptionsFidelityAnalyzer, Options class of a paper model declares no paper defaults
ADNOPT003 | AiDotNet.OptionsFidelity | Error | OptionsFidelityAnalyzer, Invalid [PaperDefault] declaration, or one together with [NoPaperDefaults]
ADNOPT004 | AiDotNet.OptionsFidelity | Error | OptionsFidelityAnalyzer, [OptionBehaviourExempt] or [NoPaperDefaults] has no reason
ADNOPT005 | AiDotNet.OptionsFidelity | Error | OptionsFidelityAnalyzer, Options fidelity baseline entry is stale
ADN0065 | AiDotNet.Performance | Error | ActivationCacheGuardAnalyzer, Backward-activation cache written without a training-pass guard (fields baselined in ModelDefectBaselines.UnguardedActivationCaches; a stale entry is ADNDEF004)
ADN0068 | AiDotNet.Performance | Error | ActivationCacheGuardAnalyzer, [KeepsActivation] declared without a reason
ADNDEFAULT001 | AiDotNet.PaperFidelity | Error | TestJustifiedDefaultAnalyzer, A default is explained by one of our tests or a test time limit (counted in TestJustifiedDefaultBaseline.txt)
ADNDEFAULT002 | AiDotNet.PaperFidelity | Error | TestJustifiedDefaultAnalyzer, Test-justified default baseline must shrink

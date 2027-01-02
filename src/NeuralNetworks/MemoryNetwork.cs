using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Memory Network, a neural network architecture designed with explicit memory components
/// for improved reasoning and question answering capabilities.
/// </summary>
/// <remarks>
/// <para>
/// Memory Networks combine neural network components with a long-term memory matrix that can be read from
/// and written to. This architecture allows the network to store information persistently and access it
/// selectively when needed, making it particularly effective for tasks requiring reasoning over facts or
/// answering questions based on provided context.
/// </para>
/// <para><b>For Beginners:</b> A Memory Network is a special type of neural network that has its own "memory storage" component.
/// 
/// Think of it like a person who has:
/// - A notebook (the memory) where they can write down important facts
/// - The ability to read specific information from their notebook when needed
/// - The ability to add new information to their notebook as they learn
/// 
/// For example, if you provided a Memory Network with several facts about a topic:
/// - It would store these facts in its memory matrix
/// - When asked a question, it would search its memory for relevant information
/// - It would use this retrieved information to formulate an answer
/// 
/// Memory Networks are particularly good at:
/// - Question answering based on a given context
/// - Reasoning tasks that require remembering multiple facts
/// - Dialog systems that need to maintain conversation history
/// - Tasks where information needs to be remembered and used later
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 50 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new MemoryNetwork&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.General)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// One question [words] or a batch of them [questions, words].
[ModelInputShapeConstraint(MinimumRank = 1, MaximumRank = 2)]
[ResearchPaper("Memory Networks", "https://arxiv.org/abs/1410.3916", Year = 2015, Authors = "Jason Weston, Sumit Chopra, Antoine Bordes")]
[PaperOptimizer(OptimizerKind.Sgd, LearningRate = 0.01,
                Source = "Weston et al. 2015, Sec. 4: memory networks are trained by stochastic "
                        + "gradient descent with the learning rate fixed to 0.01 and a margin of 0.1, "
                        + "over 10 epochs in all experiments. The margin is a loss setting rather than "
                        + "an optimizer one and is not declared. The model keeps its own Adam optimizer "
                        + "at the same 1e-2 rate and is verified against this record: plain SGD at that "
                        + "rate leaves the loss flat over a conformance run, confirmed by reverting the "
                        + "declaration alone and watching the test pass.")]
public partial class MemoryNetwork<T> : SequenceModelLayoutBase<T>
{
    private readonly MemoryNetworkOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the size of the memory (number of memory slots).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The memory size determines how many separate memory entries the network can store.
    /// Each memory slot can contain a vector of information (an embedding) that the network can later access.
    /// A larger memory size allows for storing more distinct pieces of information but increases
    /// computational requirements.
    /// </para>
    /// <para><b>For Beginners:</b> This is how many "pages" are in the network's notebook.
    /// 
    /// Think of memory size as:
    /// - The number of separate facts the network can store
    /// - The capacity of the network's memory
    /// 
    /// For example:
    /// - A memory size of 100 means the network can store 100 different pieces of information
    /// - Each piece is stored as a vector (a list of numbers) in the memory matrix
    /// 
    /// Choosing the right memory size depends on your task:
    /// - Too small: The network might not be able to store all necessary information
    /// - Too large: Could be computationally expensive and might store irrelevant details
    /// </para>
    /// </remarks>
    private readonly int _memorySize;

    /// <summary>
    /// Gets the size of each memory embedding vector.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The embedding size determines the dimensionality of each memory slot's vector representation.
    /// This controls how rich and detailed each stored memory can be. Larger embedding sizes can capture
    /// more nuanced information but require more computational resources.
    /// </para>
    /// <para><b>For Beginners:</b> This is how detailed each "note" in the network's notebook can be.
    /// 
    /// Think of embedding size as:
    /// - The amount of detail that can be stored about each fact
    /// - The richness of each memory representation
    /// 
    /// For example:
    /// - A small embedding size (like 32) might store basic information about a fact
    /// - A large embedding size (like 256) can store much more detailed and nuanced information
    /// 
    /// Higher embedding sizes allow for more complex representations but require more processing power.
    /// This is similar to how writing a detailed paragraph contains more information than just a few words.
    /// </para>
    /// </remarks>
    private readonly int _embeddingSize;

    /// <summary>
    /// Gets or sets the memory matrix that stores embeddings.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The memory matrix is the core storage component of the Memory Network. It is organized as a matrix
    /// where each row represents a separate memory slot, and each column represents a dimension in the
    /// embedding space. The network reads from and writes to this matrix during operation.
    /// </para>
    /// <para><b>For Beginners:</b> This is the actual "notebook" where information is stored.
    /// 
    /// The memory matrix:
    /// - Is organized as a table with rows and columns
    /// - Each row is a separate memory slot (a separate fact)
    /// - Each column represents one aspect of the information being stored
    /// 
    /// When the network operates:
    /// - It can read specific information from this matrix
    /// - It can update or write new information to this matrix
    /// - The matrix persists information across different inputs, acting as long-term memory
    /// 
    /// This persistent memory is what gives Memory Networks their power for reasoning tasks,
    /// as they can store and retrieve information as needed throughout a sequence of operations.
    /// </para>
    /// </remarks>
    [Buffer]
    private Matrix<T> _memory;

    /// <summary>
    /// Initializes a new instance of the <see cref="MemoryNetwork{T}"/> class with the specified architecture and memory parameters.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining the structure of the network.</param>
    /// <param name="memorySize">The number of memory slots in the memory matrix.</param>
    /// <param name="embeddingSize">The dimensionality of each memory embedding vector.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a Memory Network with the specified architecture and memory configuration.
    /// It initializes the memory matrix to the given dimensions and sets up the network layers based
    /// on the provided architecture or default configuration if no specific layers are provided.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new Memory Network with your chosen settings.
    /// 
    /// When creating a Memory Network, you specify three main things:
    /// 
    /// 1. Architecture: The basic structure of your network (input/output sizes, etc.)
    /// 
    /// 2. Memory Size: How many separate facts the network can remember
    ///    - Like choosing how many pages your notebook has
    ///    - More memory slots = more storage capacity
    /// 
    /// 3. Embedding Size: How detailed each stored fact can be
    ///    - Like deciding how much detail to write on each notebook page
    ///    - Larger embeddings = more detailed representations
    /// 
    /// Once created, the network initializes an empty memory matrix (like a blank notebook)
    /// and sets up the layers needed for processing inputs and interacting with memory.
    /// </para>
    /// </remarks>
    public MemoryNetwork()
        : this(new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 128, outputSize: 128),
               memorySize: 128, embeddingSize: 64)
    {
    }

    public MemoryNetwork(NeuralNetworkArchitecture<T> architecture, int memorySize, int embeddingSize, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ILossFunction<T>? lossFunction = null, MemoryNetworkOptions? options = null) :
        base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType))
    {
        // End-to-End Memory Networks (Sukhbaatar et al. 2015, §4.2) train the read/write
        // projections with SGD at LR 0.01 (annealed). The framework-wide AdamOptimizer default of
        // 1e-3 is calibrated for plain MLPs and is too conservative for the memory-attention path
        // here: the read is a softmax-weighted average over the (fixed) memory, so the gradient
        // reaching the key/value/output projections is small, and at 1e-3 the loss moved only ~0.1%
        // over 100 steps (below the 1% memorization bar). A paper-aligned 1e-2 gives the projections
        // enough step size to actually memorize.
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-2 }));
        SetBaseTrainOptimizer(_optimizer);
        _options = options ?? new MemoryNetworkOptions();
        Options = _options;
        _memorySize = memorySize;
        _embeddingSize = embeddingSize;
        _memory = new Matrix<T>(_memorySize, _embeddingSize);

        // Seed memory with small random values so MemoryReadLayer has something
        // non-trivial to attend over on the first forward pass. Leaving memory
        // as zeros makes keys · memory^T identically zero, so softmax produces
        // a uniform attention distribution and readValues = attention · memory
        // is also zero — every subsequent layer then sees the same constant
        // input and the network cannot discriminate between its own inputs,
        // which was the source of the scaledinput_shouldchangeoutput and
        // differentinputs_shouldproducedifferentoutputs failures. Use a small
        // Xavier-scale so downstream layers see a reasonable magnitude.
        // The memory is part of the initial weights, so the network's seed has to reproduce it too.
        var memRand = AiDotNet.Helpers.FitSeed.Start(
            UsedSeed is int seed ? AiDotNet.Helpers.FitSeed.Derive(seed, "memory") : null, out _);
        double memScale = Math.Sqrt(2.0 / (_memorySize + _embeddingSize));
        _memory = Engine.TensorRandomUniformRange<T>(
            new[] { _memorySize, _embeddingSize }, NumOps.FromDouble(-memScale), NumOps.FromDouble(memScale), memRand.Next())
            .ToMatrix();

        InitializeLayers();
    }

    /// <summary>
    /// Initializes the layers of the Memory Network based on the provided architecture.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the layers of the Memory Network. If the architecture provides specific layers,
    /// those are used directly. Otherwise, default layers appropriate for a Memory Network are created,
    /// including input encoding, memory reading, memory writing, and output layers configured with
    /// the specified memory parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the building blocks of your Memory Network.
    /// 
    /// When initializing the network:
    /// - If you provided specific layers in the architecture, those are used
    /// - If not, the network creates standard Memory Network layers automatically
    /// 
    /// The standard Memory Network layers typically include:
    /// 1. Input Encoding Layer: Converts raw input into a format suitable for memory operations
    /// 2. Memory Read Layer: Allows the network to retrieve relevant information from memory
    /// 3. Memory Write Layer: Allows the network to update memory with new information
    /// 4. Output Layer: Produces the final answer based on the input and retrieved memory
    /// 
    /// This process is like assembling all the components before the network starts processing data.
    /// Each layer has a specific role in how the network interacts with its memory.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Use default layer configuration if no layers are provided
            Layers.AddRange(LayerHelper<T>.CreateDefaultMemoryNetworkLayers(Architecture, _memorySize, _embeddingSize));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Processes input through the memory network to generate predictions.
    /// </summary>
    /// <param name="input">The input tensor to process.</param>
    /// <returns>The output tensor after processing.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the forward pass of the Memory Network. It encodes the input,
    /// uses it to calculate attention over memory slots, retrieves relevant information from memory,
    /// and combines it with the input to generate the final output.
    /// </para>
    /// <para><b>For Beginners:</b> This method processes an input through the Memory Network to get an answer.
    /// 
    /// The prediction process works like this:
    /// 1. Input Encoding: Convert the input (like a question) into an internal representation
    /// 2. Memory Attention: Determine which parts of memory are most relevant to this input
    /// 3. Memory Reading: Retrieve information from the most relevant memory slots
    /// 4. Response Generation: Combine the input with the retrieved memory to generate an answer
    /// 
    /// This is similar to how you might answer a question:
    /// - First understand the question
    /// - Then recall relevant information from your memory
    /// - Finally formulate an answer based on both the question and what you remembered
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // Set to inference mode
        SetTrainingMode(false);

        return RunLayers(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        // The base class version walks Layers with the plain single-arg
        // Forward, which misses the Memory{Read,Write}Layer memory-tensor
        // plumbing and skips the rank-1 → rank-2 reshape — both of which
        // Predict does. Without this override the tape-based training path
        // either crashes ("TensorMatMul requires tensors of rank >= 2")
        // or silently reads from an identity-memory fallback that has
        // nothing to do with _memory.
        return RunLayers(input);
    }

    private Tensor<T> RunLayers(Tensor<T> input)
    {
        // Convert memory matrix to tensor for memory-augmented layers
        var memoryTensor = Tensor<T>.FromMatrix(_memory);

        // The sentence encoder (the layers before the first memory operation) turns the question into one query
        // vector, so the network gives one answer per question.
        int firstMemoryLayer = FirstMemoryLayerIndex();
        Tensor<T> current = firstMemoryLayer > 0 ? EncodeSentence(input, firstMemoryLayer) : input;

        for (int index = Math.Max(0, firstMemoryLayer); index < Layers.Count; index++)
        {
            var layer = Layers[index];
            if (layer is MemoryReadLayer<T> memoryReadLayer)
            {
                // A custom architecture may start directly with a memory operation. The default
                // architecture starts with an embedding, where preserving rank-1 token IDs is
                // essential: EmbeddingLayer promotes them to the rank-2 matrix these operations
                // need. Reshaping before the embedding creates rank 3 downstream.
                if (current.Rank == 1)
                    current = current.Reshape([1, current.Shape[0]]);

                // MemoryReadLayer computes attention and reads from memory internally
                current = memoryReadLayer.Forward(current, memoryTensor);
            }
            else if (layer is MemoryWriteLayer<T> memoryWriteLayer)
            {
                if (current.Rank == 1)
                    current = current.Reshape([1, current.Shape[0]]);

                // MemoryWriteLayer updates memory based on input
                current = memoryWriteLayer.Forward(current, memoryTensor);
            }
            else
            {
                // Standard layer forward pass
                current = layer.Forward(current);
            }
        }

        return current;
    }

    // 1: the write layer reads the written memory back into its output. 0: it dropped that memory, and its query and key
    // weights never trained.
    private const int MemoryWriteVersion = 1;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("MemoryNetwork.$memoryWrite", MemoryWriteVersion, _ => { });
        state.RefuseLayoutsBelow("MemoryNetwork.$memoryWrite", MemoryWriteVersion, _ =>
            "This MemoryNetwork was saved by an older version, in which the memory did not reach the output of the write layer and "
            + "part of that layer never trained. The same weights would give other answers now. Train the model again.");
    }

    /// <summary>
    /// The index of the first memory read or write layer, or -1 when the architecture has none.
    /// </summary>
    private int FirstMemoryLayerIndex()
    {
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is MemoryReadLayer<T> || Layers[i] is MemoryWriteLayer<T>)
                return i;
        }

        return -1;
    }

    /// <summary>
    /// Encodes a sentence (a fact or a question) into one vector per sentence: the bag-of-words sum
    /// <c>m = Σ_j A x_j</c> of its token embeddings (Sukhbaatar et al. 2015, Sec. 4.1).
    /// </summary>
    /// <param name="sentence">Token ids: <c>[L]</c> for one sentence or <c>[B, L]</c> for a batch.</param>
    /// <param name="encoderLayerCount">How many leading layers form the encoder (those before the first memory layer).</param>
    /// <returns>The sentence vectors, <c>[B, E]</c> (<c>[1, E]</c> for a single sentence).</returns>
    /// <remarks>
    /// When the encoder adds a feature axis (an embedding lookup turns <c>[L]</c> into <c>[L, E]</c>), the token axis
    /// is summed out. An encoder that does not add an axis (a custom dense encoder over a feature vector) already
    /// yields one vector per sentence and is used as is.
    /// </remarks>
    private Tensor<T> EncodeSentence(Tensor<T> sentence, int encoderLayerCount)
    {
        Tensor<T> current = sentence;
        for (int i = 0; i < encoderLayerCount; i++)
            current = Layers[i].Forward(current);

        if (current.Rank == sentence.Rank + 1)
            current = Engine.ReduceSum(current, new[] { sentence.Rank - 1 }, keepDims: false);

        if (current.Rank == 1)
            current = current.Reshape([1, current.Shape[0]]);

        return current;
    }

    /// <summary>
    /// Calculates attention weights over memory slots based on the encoded input.
    /// </summary>
    /// <param name="encoded">The encoded input tensor.</param>
    /// <returns>Attention weights over memory slots.</returns>
    private Tensor<T> CalculateAttention(Tensor<T> encoded)
    {
        // Use the second quarter of layers for attention calculation
        int startLayerIndex = Layers.Count / 4;
        int endLayerIndex = Layers.Count / 2;

        // Convert memory matrix to tensor for MemoryReadLayer
        var memoryTensor = Tensor<T>.FromMatrix(_memory);

        Tensor<T> current = encoded;
        for (int i = startLayerIndex; i < endLayerIndex; i++)
        {
            // MemoryReadLayer requires both input and memory tensors
            current = Layers[i] is MemoryReadLayer<T> memoryReadLayer
                ? memoryReadLayer.Forward(current, memoryTensor)
                : Layers[i].Forward(current);
        }

        // Apply softmax to get normalized attention weights
        current = ApplySoftmax(current);

        return current;
    }

    /// <summary>
    /// Applies softmax normalization to attention logits.
    /// </summary>
    /// <param name="logits">The unnormalized attention logits.</param>
    /// <returns>Normalized attention weights.</returns>
    private Tensor<T> ApplySoftmax(Tensor<T> logits)
    {
        // === Vectorized softmax using IEngine (Phase B: US-GPU-015) ===
        // Apply softmax along the last axis (attention dimension)
        return Engine.Softmax(logits, -1);
    }

    /// <summary>
    /// Reads from memory using attention weights.
    /// </summary>
    /// <param name="attentionWeights">The attention weights over memory slots.</param>
    /// <returns>The weighted sum of memory content.</returns>
    private Tensor<T> ReadFromMemory(Tensor<T> attentionWeights)
    {
        int batchSize = attentionWeights._shape[0];

        // readout[b, :] = sum_m attention[b, m] * memory[m, :]  ->  attention @ memory
        var weights = Engine.TensorSlice(attentionWeights, new[] { 0, 0 }, new[] { batchSize, _memorySize });
        return Engine.TensorMatMul(weights, Tensor<T>.FromMatrix(_memory));
    }

    /// <summary>
    /// Combines the encoded input with the memory readout.
    /// </summary>
    /// <param name="encoded">The encoded input tensor.</param>
    /// <param name="memoryReadout">The memory readout tensor.</param>
    /// <returns>The combined representation.</returns>
    private Tensor<T> CombineInputAndMemory(Tensor<T> encoded, Tensor<T> memoryReadout)
    {
        int batchSize = encoded._shape[0];
        int encodedSize = encoded._shape[1];

        // [batchSize, encodedSize + embeddingSize]: the encoded input followed by the memory readout.
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorSlice(encoded, new[] { 0, 0 }, new[] { batchSize, encodedSize }),
            Engine.TensorSlice(memoryReadout, new[] { 0, 0 }, new[] { batchSize, _embeddingSize }),
        }, 1);
    }

    /// <summary>
    /// Generates the final output from the combined representation.
    /// </summary>
    /// <param name="combined">The combined input and memory representation.</param>
    /// <returns>The final output tensor.</returns>
    private Tensor<T> GenerateOutput(Tensor<T> combined)
    {
        // Use the fourth quarter of layers for output generation
        int startLayerIndex = 3 * Layers.Count / 4;

        Tensor<T> current = combined;
        for (int i = startLayerIndex; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
        }

        return current;
    }

    /// <summary>
    /// Determines whether memory should be updated during inference.
    /// </summary>
    /// <returns>True if memory should be updated; otherwise, false.</returns>
    private bool ShouldUpdateMemoryDuringInference()
    {
        // For standard Memory Networks, we typically update memory only during training
        // But some variants might update memory during inference as well
        return false;
    }

    /// <summary>
    /// Updates memory with new information.
    /// </summary>
    /// <param name="encoded">The encoded input tensor.</param>
    /// <param name="attentionWeights">The attention weights over memory slots.</param>
    private void UpdateMemory(Tensor<T> encoded, Tensor<T> attentionWeights)
    {
        // Use the third quarter of layers for memory writing
        int startLayerIndex = Layers.Count / 2;
        int endLayerIndex = 3 * Layers.Count / 4;

        // Get memory write controls from layers
        Tensor<T> current = encoded;
        for (int i = startLayerIndex; i < endLayerIndex; i++)
        {
            current = Layers[i].Forward(current);
        }

        // Extract memory update parameters
        // In a realistic implementation, we would extract:
        // - erase vector (how much to erase from existing memory)
        // - write vector (what to write to memory)
        // For simplicity, we'll just use the layer output directly as write vector
        int[] shape = current._shape;

        // Use first batch's attention and write values; the most attended slot (first on ties).
        var firstAttention = Engine.Reshape(
            Engine.TensorSlice(attentionWeights, new[] { 0, 0 }, new[] { 1, _memorySize }), new[] { _memorySize });
        int maxIndex = Engine.TensorArgMax(firstAttention, 0).ToArray()[0];

        // Weighted update of that slot: memory = (1-strength) * memory + strength * write_value
        T writeStrength = NumOps.FromDouble(0.1); // How strongly to write (small value for stability)
        WriteMemoryRow(maxIndex, current, NumOps.Subtract(NumOps.One, writeStrength), writeStrength, Math.Min(_embeddingSize, shape[1]));
    }

    /// <summary>
    /// Sets memory[row, :count] = keep * memory[row, :count] + write * source[0, :count]; the rest of the row is kept.
    /// </summary>
    private void WriteMemoryRow(int row, Tensor<T> source, T keep, T write, int count)
    {
        if (count <= 0) return;

        var oldRow = Tensor<T>.FromVector(_memory.GetRow(row));
        var written = Engine.TensorMultiplyScalar(
            Engine.Reshape(Engine.TensorSlice(source, new[] { 0, 0 }, new[] { 1, count }), new[] { count }), write);
        // A true overwrite must not read the previous value (0 * NaN/Infinity is not zero).
        var head = NumOps.Equals(keep, NumOps.Zero)
            ? written
            : Engine.TensorAdd(
                Engine.TensorMultiplyScalar(Engine.TensorSlice(oldRow, new[] { 0 }, new[] { count }), keep), written);
        var newRow = count == _embeddingSize
            ? head
            : Engine.TensorConcatenate(new[] { head, Engine.TensorSlice(oldRow, new[] { count }, new[] { _embeddingSize - count }) }, 0);
        _memory.SetRow(row, newRow.ToVector());
    }

    /// <summary>
    /// Trains the memory network on input-output pairs.
    /// </summary>
    /// <param name="input">The input tensor for training.</param>
    /// <param name="expectedOutput">The expected output tensor.</param>
    /// <remarks>
    /// <para>
    /// This method trains the Memory Network using backpropagation. It performs a forward pass through
    /// the network, calculates the loss between predictions and expected outputs, computes gradients,
    /// and updates the network parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the Memory Network to give correct answers.
    /// 
    /// The training process works like this:
    /// 1. Make a prediction using the current network parameters
    /// 2. Compare the prediction to the expected output
    /// 3. Calculate the error (how wrong the prediction was)
    /// 4. Update the network parameters to reduce this error
    /// 5. Optionally update memory with new information
    /// 
    /// Over time, this process helps the network:
    /// - Learn how to encode inputs effectively
    /// - Learn which memory slots to pay attention to for different inputs
    /// - Learn how to combine memory and input to produce correct outputs
    /// - Build up a useful memory of facts and information
    /// </para>
    /// </remarks>
    /// <summary>
    /// Persistent Adam optimizer for stable training.
    /// </summary>
    #pragma warning disable CS0169
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainOptimizer;
#pragma warning restore CS0169

    /// <summary>
    /// Calculates mean squared error between predictions and expected outputs.
    /// </summary>
    /// <param name="predictions">The predicted output tensor.</param>
    /// <param name="expected">The expected output tensor.</param>
    /// <returns>The mean squared error loss value.</returns>
    private T CalculateMeanSquaredError(Tensor<T> predictions, Tensor<T> expected)
    {
        // Verify tensor shapes match
        if (!AreShapesCompatible(predictions._shape, expected._shape))
        {
            throw new ArgumentException("Prediction and expected output shapes must be compatible");
        }

        // 2D [batch, features] and 3D [batch, sequence, features] tensors are averaged over every
        // element; any other rank is rejected rather than returning 0 / 0.
        if (predictions.Shape.Length != 2 && predictions.Shape.Length != 3)
        {
            throw new ArgumentException(
                $"Mean squared error needs 2D [batch, features] or 3D [batch, sequence, features] tensors; got rank {predictions.Shape.Length}.",
                nameof(predictions));
        }

        var diff = Engine.TensorSubtract(predictions, expected);
        T sumSquaredDiff = Engine.TensorSum(Engine.TensorMultiply(diff, diff));

        // Calculate mean
        return NumOps.Divide(sumSquaredDiff, NumOps.FromDouble(predictions.Length));
    }

    /// <summary>
    /// Checks if two tensor shapes are compatible for element-wise operations.
    /// </summary>
    /// <param name="shape1">The first tensor shape.</param>
    /// <param name="shape2">The second tensor shape.</param>
    /// <returns>True if the shapes are compatible; otherwise, false.</returns>
    private bool AreShapesCompatible(int[] shape1, int[] shape2)
    {
        // Same rank tensors with the same dimensions are compatible
        if (shape1.Length == shape2.Length)
        {
            for (int i = 0; i < shape1.Length; i++)
            {
                if (shape1[i] != shape2[i])
                {
                    return false;
                }
            }
            return true;
        }

        return false;
    }

    /// <summary>
    /// Calculates gradients for output layer based on predictions and expected outputs.
    /// </summary>
    /// <param name="predictions">The predicted output tensor.</param>
    /// <param name="expected">The expected output tensor.</param>
    /// <returns>The gradient tensor for the output layer.</returns>
    private Tensor<T> CalculateOutputGradients(Tensor<T> predictions, Tensor<T> expected)
    {
        // Verify tensor shapes match
        if (!AreShapesCompatible(predictions._shape, expected._shape))
        {
            throw new ArgumentException("Prediction and expected output shapes must be compatible");
        }

        // For MSE loss, gradient is 2 * (predictions - expected) / N
        // We can simplify to (predictions - expected) and adjust learning rate.
        // Only 2D and 3D tensors get a gradient; other ranks stay zero, as before.
        if (predictions.Shape.Length != 2 && predictions.Shape.Length != 3)
        {
            return new Tensor<T>(predictions._shape);
        }

        return Engine.TensorSubtract(predictions, expected);
    }

    /// <summary>
    /// Updates the memory network parameters based on calculated gradients.
    /// </summary>
    private void UpdateMemoryNetworkParameters()
    {
        // Simple learning rate for gradient descent
        T learningRate = NumOps.FromDouble(0.01);

        // Update parameters for each layer
        foreach (var layer in Layers)
        {
            if (layer.SupportsTraining && layer.ParameterCount > 0)
            {
                layer.UpdateParameters(learningRate);
            }
        }
    }


    /// <summary>
    /// Gets metadata about the memory network model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the memory network.</returns>
    /// <remarks>
    /// <para>
    /// This method returns comprehensive metadata about the Memory Network, including its architecture,
    /// memory configuration, and other relevant parameters. This information is useful for model
    /// management, tracking experiments, and reporting.
    /// </para>
    /// <para><b>For Beginners:</b> This provides detailed information about your Memory Network.
    /// 
    /// The metadata includes:
    /// - What this model is and what it does
    /// - Details about the network architecture
    /// - Information about the memory configuration
    /// - Statistics about the current memory state
    /// 
    /// This information is useful for:
    /// - Documentation
    /// - Comparing different memory network configurations
    /// - Debugging and analysis
    /// - Tracking memory usage and performance
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        // Calculate memory statistics
        var memoryValues = Tensor<T>.FromMatrix(_memory).Cast<double>();
        double avgMemValue = Engine.TensorSum(memoryValues) / ((double)_memorySize * _embeddingSize);
        double minMemValue = Engine.TensorMinValue(memoryValues);
        double maxMemValue = Engine.TensorMaxValue(memoryValues);

        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "MemorySize", _memorySize },
                { "EmbeddingSize", _embeddingSize },
                { "TotalParameters", ParameterCount },
                { "LayerCount", Layers.Count },
                { "AvgMemoryValue", avgMemValue },
                { "MinMemoryValue", minMemValue },
                { "MaxMemoryValue", maxMemValue },
                { "MemoryTotalElements", _memorySize * _embeddingSize }
            }
        };
    }

    /// <summary>
    /// Serializes memory network-specific data to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This method saves the state of the Memory Network to a binary stream. It serializes memory network-specific
    /// parameters like the memory matrix contents, allowing the complete state to be restored later.
    /// </para>
    /// <para><b>For Beginners:</b> This saves the complete state of your Memory Network to a file.
    /// 
    /// When saving the Memory Network:
    /// - Memory matrix contents are saved (all the stored facts and information)
    /// - Configuration parameters are saved
    /// - Neural network parameters are saved
    /// 
    /// This allows you to:
    /// - Save your progress and continue training later
    /// - Share trained models with others
    /// - Deploy models in applications
    /// - Preserve the memory of facts the network has learned
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes memory network-specific data from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This method loads the state of a previously saved Memory Network from a binary stream. It restores
    /// memory network-specific parameters like the memory matrix contents, allowing the model to
    /// continue from exactly where it left off.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a complete Memory Network from a saved file.
    /// 
    /// When loading the Memory Network:
    /// - Memory matrix contents are restored (all the stored facts)
    /// - Configuration parameters are restored
    /// - Neural network parameters are restored
    /// 
    /// This lets you:
    /// - Continue working with a model exactly where you left off
    /// - Use a model that someone else has trained
    /// - Deploy pre-trained models in applications
    /// - Restore the memory of facts the network had previously learned
    /// </para>
    /// </remarks>


    /// <summary>
    /// Stores a new fact in memory.
    /// </summary>
    /// <param name="fact">The fact to store, as a tensor.</param>
    /// <remarks>
    /// <para>
    /// This method adds a new fact to the memory of the network. It encodes the fact using the input
    /// encoding layers, finds the least recently used memory slot, and stores the encoded fact there.
    /// This allows for explicit memory updates beyond what happens during normal training.
    /// </para>
    /// <para><b>For Beginners:</b> This directly adds a new fact to the network's memory.
    /// 
    /// When adding a fact:
    /// - The fact is first encoded into an embedding (internal representation)
    /// - The system finds an appropriate memory slot to store it
    /// - The encoded fact is written to that memory slot
    /// 
    /// This provides a way to directly add knowledge to the memory network
    /// without having to train it on examples, which can be useful for
    /// quickly updating the network's knowledge base.
    /// </para>
    /// </remarks>
    public void StoreFact(Tensor<T> fact)
    {
        if (fact is null) throw new ArgumentNullException(nameof(fact));
        int firstMemoryLayer = FirstMemoryLayerIndex();
        if (firstMemoryLayer < 1)
            throw new InvalidOperationException(
                "StoreFact needs a sentence encoder (at least one layer before the first memory layer).");

        // One memory vector per fact: the bag-of-words sum of the fact's token embeddings. A [B, L] batch stores B facts.
        Tensor<T> encoded = EncodeSentence(fact, firstMemoryLayer);
        int count = Math.Min(_embeddingSize, encoded.Shape[1]);

        // The slots are ranked once, before any write, from least to most used: usage is each memory row's squared L2
        // norm, first on ties. The batch's facts take the slots in that order, each slot once, so a fact cannot land
        // on a slot an earlier fact of the same batch just filled (a fact with a small norm would otherwise remain
        // the least used row and be overwritten). Only a batch larger than the memory wraps around the ranking.
        var memory = Tensor<T>.FromMatrix(_memory);
        var usage = Engine.ReduceSum(Engine.TensorMultiply(memory, memory), new[] { 1 }, false).Cast<double>().ToArray();
        var slotOrder = Enumerable.Range(0, usage.Length).OrderBy(slot => usage[slot]).ToArray();
        if (slotOrder.Length == 0)
            throw new InvalidOperationException("The memory has no slots to store a fact in.");
        for (int row = 0; row < encoded.Shape[0]; row++)
        {
            WriteMemoryRow(slotOrder[row % slotOrder.Length],
                Engine.TensorSlice(encoded, new[] { row, 0 }, new[] { 1, encoded.Shape[1] }),
                NumOps.Zero, NumOps.One, count);
        }
    }

    /// <summary>
    /// Queries the memory network with a question and returns the answer.
    /// </summary>
    /// <param name="question">The question tensor.</param>
    /// <returns>The answer tensor.</returns>
    /// <remarks>
    /// <para>
    /// This method is a wrapper around the Predict method that is semantically meaningful
    /// for question answering tasks, which are a common use case for Memory Networks.
    /// </para>
    /// <para><b>For Beginners:</b> This asks the Memory Network a question and gets an answer.
    /// 
    /// When asking a question:
    /// - The question is processed through the network
    /// - The network accesses relevant information from its memory
    /// - It combines the question with retrieved memory to generate an answer
    /// 
    /// This is the most common way to use a Memory Network once it's trained,
    /// especially for question answering and reasoning tasks.
    /// </para>
    /// </remarks>
    public Tensor<T> AnswerQuestion(Tensor<T> question)
    {
        return Predict(question);
    }
}

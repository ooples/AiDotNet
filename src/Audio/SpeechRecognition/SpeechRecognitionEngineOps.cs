using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.SpeechRecognition;

/// <summary>
/// Whole-tensor helpers shared by the speech recognition models (CTC greedy decoding, streaming buffers).
/// </summary>
internal static class SpeechRecognitionEngineOps
{
    private static bool IsDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Returns the arg-max vocabulary index of every frame of <c>[frames, vocab]</c> logits
    /// (a rank-1 <c>[vocab]</c> tensor is treated as a single frame).
    /// </summary>
    /// <remarks>
    /// NaN logits never win (they are mapped to negative infinity first) and ties go to the lowest index,
    /// so a frame whose logits are all NaN or negative infinity decodes to index 0.
    /// </remarks>
    internal static int[] FrameArgMax<T>(Tensor<T> logits)
    {
        var engine = AiDotNetEngine.Current;
        int numFrames = logits.Rank >= 2 ? logits.Shape[0] : 1;
        int vocabSize = logits.Rank >= 2 ? logits.Shape[^1] : logits.Shape[0];
        if (IsDirectCpu<T>() && IsDirectTensor(logits)
            && (long)numFrames * vocabSize == logits.Length && vocabSize > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new int[numFrames];
            if (numFrames == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                for (int t = 0; t < numFrames; t++)
                {
                    int off = t * vocabSize;
                    int bestIdx = 0;
                    double first = Unsafe.Add(ref src, off);
                    double bestVal = double.IsNaN(first) ? double.NegativeInfinity : first;
                    for (int v = 1; v < vocabSize; v++)
                    {
                        double val = Unsafe.Add(ref src, off + v);
                        if (!double.IsNaN(val) && val > bestVal)
                        {
                            bestVal = val;
                            bestIdx = v;
                        }
                    }

                    result[t] = bestIdx;
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                for (int t = 0; t < numFrames; t++)
                {
                    int off = t * vocabSize;
                    int bestIdx = 0;
                    float first = Unsafe.Add(ref src, off);
                    float bestVal = float.IsNaN(first) ? float.NegativeInfinity : first;
                    for (int v = 1; v < vocabSize; v++)
                    {
                        float val = Unsafe.Add(ref src, off + v);
                        if (!float.IsNaN(val) && val > bestVal)
                        {
                            bestVal = val;
                            bestIdx = v;
                        }
                    }

                    result[t] = bestIdx;
                }
            }

            return result;
        }

        var frames = logits.Reshape([numFrames, vocabSize]);
        var cleaned = AiDotNet.Helpers.NanToNumHelper.Apply(engine, frames, double.NegativeInfinity, double.PositiveInfinity, double.NegativeInfinity);
        return engine.TensorArgMax(cleaned, 1).ToArray();
    }

    /// <summary>
    /// CTC greedy collapse: drops a frame's token when it is the blank or repeats the previous frame's token.
    /// </summary>
    internal static List<int> CollapseCtcFrames(int[] frameTokens, int blankIndex)
    {
        var tokens = new List<int>();
        int prevToken = -1;
        foreach (int token in frameTokens)
        {
            if (token != blankIndex && token != prevToken)
            {
                tokens.Add(token);
            }

            prevToken = token;
        }

        return tokens;
    }

    /// <summary>
    /// Concatenates buffered audio chunks (each read in flat order) into one new rank-1 tensor.
    /// </summary>
    internal static Tensor<T> ConcatFlat<T>(IReadOnlyList<Tensor<T>> chunks)
    {
        if (chunks.Count == 1)
        {
            return new Tensor<T>(chunks[0].ToArray(), [chunks[0].Length]);
        }

        if (IsDirectCpu<T>())
        {
            bool allDirect = true;
            int total = 0;
            for (int i = 0; i < chunks.Count; i++)
            {
                if (!IsDirectTensor(chunks[i]))
                {
                    allDirect = false;
                    break;
                }

                total = checked(total + chunks[i].Length);
            }

            if (allDirect)
            {
                var result = new Tensor<T>(new[] { total });
                var dst = result.AsWritableSpan();
                int offset = 0;
                for (int i = 0; i < chunks.Count; i++)
                {
                    var src = chunks[i].AsSpan();
                    src.CopyTo(dst.Slice(offset));
                    offset += src.Length;
                }

                return result;
            }
        }

        var flat = new List<Tensor<T>>(chunks.Count);
        foreach (var chunk in chunks)
        {
            flat.Add(chunk.Reshape([chunk.Length]));
        }

        return AiDotNetEngine.Current.Concat(flat, 0);
    }

    /// <summary>
    /// The mean of <paramref name="rows"/> per-utterance losses, each divided by the count before it is added (the
    /// result stays on the gradient tape). Summing first and dividing after overflows T (Half: 65504) for a batch
    /// whose losses are each representable, the way the double sum it replaces did not.
    /// </summary>
    internal static Tensor<T> MeanLoss<T>(IEngine engine, int rows, Func<int, Tensor<T>> lossOfRow)
    {
        if (rows < 1) throw new ArgumentException("No audio.", nameof(rows));
        if (lossOfRow is null) throw new ArgumentNullException(nameof(lossOfRow));

        var numOps = MathHelper.GetNumericOperations<T>();
        var share = numOps.FromDouble(1.0 / rows);
        Tensor<T>? total = null;
        for (int r = 0; r < rows; r++)
        {
            var part = engine.TensorMultiplyScalar(lossOfRow(r), share);
            total = total is null ? part : engine.TensorAdd(total, part);
        }

        return total ?? throw new ArgumentException("No audio.", nameof(rows));
    }

    /// <summary>
    /// CTC prefix beam search (Graves et al. 2006; Hannun et al. 2014, "First-Pass Large Vocabulary
    /// Continuous Speech Recognition using Bi-Directional Recurrent DNNs", Algorithm 1).
    /// </summary>
    /// <remarks>
    /// Every prefix keeps two log-probabilities: paths ending in blank (p_b) and paths ending in a
    /// symbol (p_nb). Per frame a prefix is extended by blank (stays, into p_b), by repeating its last
    /// symbol (stays, collapsed, into p_nb), or by a new symbol (grows; a repeat of the last symbol only
    /// counts from p_b because it needs a separating blank). Candidates that reach the same prefix are
    /// merged with log-sum-exp and the <paramref name="beamWidth"/> best prefixes by p_b + p_nb survive.
    /// Symbol extensions are restricted to the frame's <paramref name="beamWidth"/> most likely
    /// non-blank symbols. Logits are <c>[frames, vocab]</c> (rank 1 = one frame).
    /// </remarks>
    internal static List<int> CtcPrefixBeamSearch<T>(Tensor<T> logits, int beamWidth, int blankIndex)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int numFrames = logits.Rank >= 2 ? logits.Shape[0] : 1;
        int vocabSize = logits.Rank >= 2 ? logits.Shape[^1] : logits.Shape[0];
        if (beamWidth < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(beamWidth), "Beam width must be at least 1.");
        }

        if (blankIndex < 0 || blankIndex >= vocabSize)
        {
            throw new ArgumentOutOfRangeException(nameof(blankIndex), "Blank index must be inside the vocabulary.");
        }

        if (IsDirectCpu<T>() && IsDirectTensor(logits)
            && (long)numFrames * vocabSize == logits.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var direct = CtcPrefixBeamSearchDirect(logits, numFrames, vocabSize, beamWidth, blankIndex);
            if (direct != null)
            {
                return direct;
            }
        }

        // log(0) is represented by the most negative finite value (sums are floored there again) so that
        // differences inside log-add-exp stay finite.
        T logZero = numOps.MinValue;
        var frames = logits.Reshape([numFrames, vocabSize]);
        var logProbs = engine.TensorClamp(engine.TensorLogSoftmax(frames, 1), logZero, numOps.Zero);

        int charCount = Math.Min(beamWidth, vocabSize - 1);
        int[] topChars = Array.Empty<int>();
        if (charCount > 0)
        {
            var blankMask = new bool[numFrames * vocabSize];
            for (int t = 0; t < numFrames; t++)
            {
                blankMask[t * vocabSize + blankIndex] = true;
            }

            var nonBlank = engine.TensorMaskedFill(logProbs, blankMask, logZero);
            engine.TensorTopK(nonBlank, charCount, 1, out var topIndices);
            topChars = topIndices.ToArray();
        }

        var prefixes = new List<int[]> { Array.Empty<int>() };
        var pb = new Tensor<T>(new[] { numOps.Zero }, [1]);
        var pnb = new Tensor<T>(new[] { logZero }, [1]);

        for (int t = 0; t < numFrames; t++)
        {
            var frameLogProbs = engine.TensorSelect(logProbs, 0, t);
            int beamCount = prefixes.Count;
            int extCount = beamCount * charCount;
            int candidateCount = 2 * beamCount + extCount;

            // Candidate layout: [0, B) blank extension, [B, 2B) collapsed repeat, [2B, 2B + B*K) new symbol.
            var lastIdx = new int[beamCount];
            var hasLast = new bool[beamCount];
            var blankIdx = new int[beamCount];
            var charIdx = new int[extCount];
            var charBeam = new int[extCount];
            var isRepeat = new bool[extCount];
            var groupOf = new int[candidateCount];
            // Intern surviving sequences once per frame. Extension identity is (parent, symbol),
            // so an extension lookup neither formats strings nor copies a candidate prefix.
            var edges = new Dictionary<(int Parent, int Symbol), int>();
            int nextIdentity = 1;
            int Intern(int parent, int symbol)
            {
                var key = (parent, symbol);
                if (!edges.TryGetValue(key, out int id)) edges[key] = id = nextIdentity++;
                return id;
            }
            var identities = new int[beamCount];
            for (int b = 0; b < beamCount; b++)
            {
                int id = 0;
                foreach (int symbol in prefixes[b]) id = Intern(id, symbol);
                identities[b] = id;
            }
            var groupIds = new Dictionary<int, int>();
            var groupPrefixes = new List<int[]>();
            int Group(int id, int[] prefix, int? symbol = null)
            {
                if (groupIds.TryGetValue(id, out int group)) return group;
                group = groupPrefixes.Count;
                groupIds[id] = group;
                if (symbol.HasValue)
                {
                    var extended = new int[prefix.Length + 1];
                    Array.Copy(prefix, extended, prefix.Length);
                    extended[prefix.Length] = symbol.Value;
                    groupPrefixes.Add(extended);
                }
                else groupPrefixes.Add(prefix);
                return group;
            }
            // Register survivors first so extensions into them reuse their existing arrays.
            for (int b = 0; b < beamCount; b++) Group(identities[b], prefixes[b]);

            for (int b = 0; b < beamCount; b++)
            {
                var prefix = prefixes[b];
                hasLast[b] = prefix.Length > 0;
                lastIdx[b] = hasLast[b] ? prefix[prefix.Length - 1] : blankIndex;
                blankIdx[b] = blankIndex;
                int group = groupIds[identities[b]];
                groupOf[b] = group;
                groupOf[beamCount + b] = group;
                for (int k = 0; k < charCount; k++)
                {
                    int e = b * charCount + k;
                    int c = topChars[t * charCount + k];
                    charIdx[e] = c;
                    charBeam[e] = b;
                    isRepeat[e] = hasLast[b] && c == lastIdx[b];
                    if (c == blankIndex)
                    {
                        groupOf[2 * beamCount + e] = -1;
                        continue;
                    }

                    groupOf[2 * beamCount + e] = Group(Intern(identities[b], c), prefix, c);
                }
            }

            var total = engine.TensorLogAddExp(pb, pnb);
            var pbBlank = engine.TensorMax(engine.TensorAdd(total, engine.TensorIndexSelect(frameLogProbs, IntVector(blankIdx), 0)), logZero);
            var pnbRepeat = engine.TensorWhere(
                hasLast,
                engine.TensorMax(engine.TensorAdd(pnb, engine.TensorIndexSelect(frameLogProbs, IntVector(lastIdx), 0)), logZero),
                Filled(beamCount, logZero));

            var pbParts = new List<Tensor<T>> { pbBlank, Filled(beamCount + extCount, logZero) };
            var pnbParts = new List<Tensor<T>> { Filled(beamCount, logZero), pnbRepeat };
            if (extCount > 0)
            {
                var beamIndex = IntVector(charBeam);
                var extBase = engine.TensorWhere(
                    isRepeat,
                    engine.TensorIndexSelect(pb, beamIndex, 0),
                    engine.TensorIndexSelect(total, beamIndex, 0));
                pnbParts.Add(engine.TensorMax(engine.TensorAdd(extBase, engine.TensorIndexSelect(frameLogProbs, IntVector(charIdx), 0)), logZero));
            }

            var candidatePb = engine.Concat(pbParts, 0);
            var candidatePnb = engine.Concat(pnbParts, 0);

            // Merge candidates reaching the same prefix: log-sum-exp over each group's members.
            // Candidates that reach no prefix (a blank among the top symbols) go to a discard slot after the groups.
            int groupCount = groupPrefixes.Count;
            var groupIndex = IntVector(Array.ConvertAll(groupOf, g => g >= 0 ? g : groupCount));

            var groupPb = GroupLogSumExp(engine, candidatePb, groupIndex, groupCount);
            var groupPnb = GroupLogSumExp(engine, candidatePnb, groupIndex, groupCount);
            var groupTotal = engine.TensorLogAddExp(groupPb, groupPnb);

            int keep = Math.Min(beamWidth, groupCount);
            engine.TensorTopK(groupTotal.Reshape([1, groupCount]), keep, 1, out var bestGroups);
            int[] selected = bestGroups.ToArray();
            var selectedIndex = IntVector(selected);

            // Copy the survivors out of engine buffers: they are read again on the next frame.
            pb = new Tensor<T>(engine.TensorIndexSelect(groupPb, selectedIndex, 0).ToArray(), [keep]);
            pnb = new Tensor<T>(engine.TensorIndexSelect(groupPnb, selectedIndex, 0).ToArray(), [keep]);
            var survivors = new List<int[]>(keep);
            foreach (int g in selected)
            {
                survivors.Add(groupPrefixes[g]);
            }

            prefixes = survivors;
        }

        return new List<int>(prefixes[0]);
    }


    /// <summary>
    /// log-sum-exp of the candidates of each group: log(sum_j exp(c_j - m_g)) + m_g with m_g the group's largest
    /// candidate. One entry per candidate (scatter max, then scatter add), not a dense [groups, candidates] mask:
    /// a beam of B with K symbols has B (K + 2) candidates in about as many groups, so the dense form grows with
    /// B^2 K^2 per frame (17 million entries at B = 64, K = 64). Slot <paramref name="groupCount"/> is a discard
    /// slot and is dropped; every real group has at least one candidate and the candidates are finite.
    /// </summary>
    private static Tensor<T> GroupLogSumExp<T>(IEngine engine, Tensor<T> candidates, Tensor<int> groupIndex, int groupCount)
    {
        var peaks = engine.ScatterMax(candidates, groupIndex, out _, 0, groupCount + 1);
        var shifted = engine.TensorSubtract(candidates, engine.TensorIndexSelect(peaks, groupIndex, 0));
        var sums = engine.ScatterAdd(engine.TensorExp(shifted), groupIndex, 0, groupCount + 1);
        var merged = engine.TensorAdd(engine.TensorLog(sums), peaks);
        return engine.TensorSlice(merged, [0], [groupCount]);
    }

    private static Tensor<int> IntVector(int[] values) => new Tensor<int>(values, [values.Length]);

    private static Tensor<T> Filled<T>(int length, T value)
    {
        var tensor = new Tensor<T>([length]);
        tensor.Fill(value);
        return tensor;
    }

    /// <summary>
    /// Most prefix groups one frame of <see cref="CtcPrefixBeamSearchDirect{T}"/> may hold; a frame that
    /// needs more (beam count times (symbols + 1)) is decoded by the engine path instead.
    /// </summary>
    private const long CtcDirectMaxGroups = 1L << 24;

    /// <summary>
    /// Allocation-free prefix beam search for dense float/double logits. Prefixes are nodes of a trie
    /// (parent, symbol); after pruning, nodes no surviving prefix descends from are released once the
    /// trie has doubled since the last release. Returns <c>null</c> when a frame's candidate groups
    /// exceed <see cref="CtcDirectMaxGroups"/>, so the caller decodes on the engine path.
    /// </summary>
    private static List<int>? CtcPrefixBeamSearchDirect<T>(
        Tensor<T> logits, int numFrames, int vocabSize, int beamWidth, int blankIndex)
    {
        if (numFrames == 0)
        {
            return new List<int>();
        }

        bool isDouble = typeof(T) == typeof(double);
        double logZero = isDouble ? double.MinValue : float.MinValue;
        int charCount = Math.Min(beamWidth, vocabSize - 1);
        // A frame that starts with one prefix produces at most charCount + 1 groups; scratch grows
        // with the beam instead of reserving beamWidth * (charCount + 1) up front.
        int groupCapacity = charCount + 1;
        int initialNodes = (int)Math.Min(4096L, Math.Max(16L, (long)beamWidth * 4));
        int compactThreshold = Math.Max(1024, initialNodes);

        var nodeParent = new List<int>(initialNodes) { -1 };
        var nodeSymbol = new List<int>(initialNodes) { -1 };
        var edgeToNode = new Dictionary<long, int>(initialNodes);
        var nodeToGroup = new Dictionary<int, int>();

        double[] logProbs = ArrayPool<double>.Shared.Rent(vocabSize);
        int[] topChars = charCount > 0 ? ArrayPool<int>.Shared.Rent(charCount) : Array.Empty<int>();
        double[] topVals = charCount > 0 ? ArrayPool<double>.Shared.Rent(charCount) : Array.Empty<double>();
        int[] beamNodes = ArrayPool<int>.Shared.Rent(beamWidth);
        double[] beamPb = ArrayPool<double>.Shared.Rent(beamWidth);
        double[] beamPnb = ArrayPool<double>.Shared.Rent(beamWidth);
        int[] nextNodes = ArrayPool<int>.Shared.Rent(beamWidth);
        double[] nextPb = ArrayPool<double>.Shared.Rent(beamWidth);
        double[] nextPnb = ArrayPool<double>.Shared.Rent(beamWidth);
        int[] groupNodes = ArrayPool<int>.Shared.Rent(groupCapacity);
        double[] groupPb = ArrayPool<double>.Shared.Rent(groupCapacity);
        double[] groupPnb = ArrayPool<double>.Shared.Rent(groupCapacity);
        int[] bestGroups = ArrayPool<int>.Shared.Rent(beamWidth);
        double[] bestTotals = ArrayPool<double>.Shared.Rent(beamWidth);

        try
        {
            int beamCount = 1;
            beamNodes[0] = 0;
            beamPb[0] = 0.0;
            beamPnb[0] = logZero;

            var span = logits.AsSpan();
            for (int t = 0; t < numFrames; t++)
            {
                long frameGroups = (long)beamCount * (charCount + 1);
                if (frameGroups > CtcDirectMaxGroups)
                {
                    return null;
                }

                if (frameGroups > groupCapacity)
                {
                    groupCapacity = (int)frameGroups;
                    ArrayPool<int>.Shared.Return(groupNodes);
                    ArrayPool<double>.Shared.Return(groupPb);
                    ArrayPool<double>.Shared.Return(groupPnb);
                    groupNodes = ArrayPool<int>.Shared.Rent(groupCapacity);
                    groupPb = ArrayPool<double>.Shared.Rent(groupCapacity);
                    groupPnb = ArrayPool<double>.Shared.Rent(groupCapacity);
                }

                int rowOff = t * vocabSize;
                double maxLogit = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                    for (int v = 0; v < vocabSize; v++)
                    {
                        double val = Unsafe.Add(ref src, rowOff + v);
                        logProbs[v] = val;
                        if (val > maxLogit)
                        {
                            maxLogit = val;
                        }
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                    for (int v = 0; v < vocabSize; v++)
                    {
                        double val = Unsafe.Add(ref src, rowOff + v);
                        logProbs[v] = val;
                        if (val > maxLogit)
                        {
                            maxLogit = val;
                        }
                    }
                }

                double sumExp = 0.0;
                for (int v = 0; v < vocabSize; v++)
                {
                    sumExp += Math.Exp(logProbs[v] - maxLogit);
                }

                double logSumExp = maxLogit + Math.Log(sumExp);
                int topFilled = 0;
                for (int v = 0; v < vocabSize; v++)
                {
                    double lp = logProbs[v] - logSumExp;
                    if (lp < logZero) lp = logZero;
                    else if (lp > 0.0) lp = 0.0;
                    if (!isDouble) lp = (float)lp;
                    logProbs[v] = lp;

                    if (charCount > 0 && v != blankIndex)
                    {
                        if (topFilled < charCount)
                        {
                            int pos = topFilled;
                            while (pos > 0 && topVals[pos - 1] < lp)
                            {
                                topVals[pos] = topVals[pos - 1];
                                topChars[pos] = topChars[pos - 1];
                                pos--;
                            }

                            topVals[pos] = lp;
                            topChars[pos] = v;
                            topFilled++;
                        }
                        else if (lp > topVals[charCount - 1])
                        {
                            int pos = charCount - 1;
                            while (pos > 0 && topVals[pos - 1] < lp)
                            {
                                topVals[pos] = topVals[pos - 1];
                                topChars[pos] = topChars[pos - 1];
                                pos--;
                            }

                            topVals[pos] = lp;
                            topChars[pos] = v;
                        }
                    }
                }

                nodeToGroup.Clear();
                int groupCount = 0;
                double lpBlank = logProbs[blankIndex];

                // Register survivors first (preserves group ordering).
                for (int b = 0; b < beamCount; b++)
                {
                    int node = beamNodes[b];
                    if (!nodeToGroup.TryGetValue(node, out int g))
                    {
                        g = groupCount++;
                        nodeToGroup[node] = g;
                        groupNodes[g] = node;
                        groupPb[g] = logZero;
                        groupPnb[g] = logZero;
                    }
                }

                for (int b = 0; b < beamCount; b++)
                {
                    int node = beamNodes[b];
                    int gSelf = nodeToGroup[node];
                    double pbVal = beamPb[b];
                    double pnbVal = beamPnb[b];
                    double totVal = LogAddExpClamped(pbVal, pnbVal, logZero, isDouble);

                    double candBlank = ClampFloor(totVal + lpBlank, logZero, isDouble);
                    groupPb[gSelf] = LogAddExpClamped(groupPb[gSelf], candBlank, logZero, isDouble);

                    int lastSym = nodeSymbol[node];
                    bool hasLast = lastSym >= 0;
                    if (hasLast)
                    {
                        double candRep = ClampFloor(pnbVal + logProbs[lastSym], logZero, isDouble);
                        groupPnb[gSelf] = LogAddExpClamped(groupPnb[gSelf], candRep, logZero, isDouble);
                    }

                    for (int k = 0; k < charCount; k++)
                    {
                        int c = topChars[k];
                        if (c == blankIndex) continue;
                        double extBase = (hasLast && c == lastSym) ? pbVal : totVal;
                        double candExt = ClampFloor(extBase + logProbs[c], logZero, isDouble);

                        long edgeKey = ((long)node << 32) | (uint)c;
                        if (!edgeToNode.TryGetValue(edgeKey, out int childNode))
                        {
                            childNode = nodeParent.Count;
                            nodeParent.Add(node);
                            nodeSymbol.Add(c);
                            edgeToNode[edgeKey] = childNode;
                        }

                        if (!nodeToGroup.TryGetValue(childNode, out int gChild))
                        {
                            gChild = groupCount++;
                            nodeToGroup[childNode] = gChild;
                            groupNodes[gChild] = childNode;
                            groupPb[gChild] = logZero;
                            groupPnb[gChild] = logZero;
                        }

                        groupPnb[gChild] = LogAddExpClamped(groupPnb[gChild], candExt, logZero, isDouble);
                    }
                }

                int keep = Math.Min(beamWidth, groupCount);
                int bestFilled = 0;
                for (int g = 0; g < groupCount; g++)
                {
                    double gt = LogAddExpClamped(groupPb[g], groupPnb[g], logZero, isDouble);
                    if (bestFilled < keep)
                    {
                        int pos = bestFilled;
                        while (pos > 0 && bestTotals[pos - 1] < gt)
                        {
                            bestTotals[pos] = bestTotals[pos - 1];
                            bestGroups[pos] = bestGroups[pos - 1];
                            pos--;
                        }

                        bestTotals[pos] = gt;
                        bestGroups[pos] = g;
                        bestFilled++;
                    }
                    else if (gt > bestTotals[keep - 1])
                    {
                        int pos = keep - 1;
                        while (pos > 0 && bestTotals[pos - 1] < gt)
                        {
                            bestTotals[pos] = bestTotals[pos - 1];
                            bestGroups[pos] = bestGroups[pos - 1];
                            pos--;
                        }

                        bestTotals[pos] = gt;
                        bestGroups[pos] = g;
                    }
                }

                for (int i = 0; i < keep; i++)
                {
                    int g = bestGroups[i];
                    nextNodes[i] = groupNodes[g];
                    nextPb[i] = groupPb[g];
                    nextPnb[i] = groupPnb[g];
                }

                beamCount = keep;
                int[] tmpN = beamNodes; beamNodes = nextNodes; nextNodes = tmpN;
                double[] tmpPb = beamPb; beamPb = nextPb; nextPb = tmpPb;
                double[] tmpPnb = beamPnb; beamPnb = nextPnb; nextPnb = tmpPnb;

                if (nodeParent.Count > compactThreshold)
                {
                    CompactPrefixTrie(nodeParent, nodeSymbol, edgeToNode, beamNodes, beamCount);
                    compactThreshold = Math.Max(compactThreshold, 2 * nodeParent.Count);
                }
            }

            var output = new List<int>();
            int cur = beamNodes[0];
            while (cur > 0)
            {
                output.Add(nodeSymbol[cur]);
                cur = nodeParent[cur];
            }

            output.Reverse();
            return output;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(logProbs);
            if (topChars.Length > 0) ArrayPool<int>.Shared.Return(topChars);
            if (topVals.Length > 0) ArrayPool<double>.Shared.Return(topVals);
            ArrayPool<int>.Shared.Return(beamNodes);
            ArrayPool<double>.Shared.Return(beamPb);
            ArrayPool<double>.Shared.Return(beamPnb);
            ArrayPool<int>.Shared.Return(nextNodes);
            ArrayPool<double>.Shared.Return(nextPb);
            ArrayPool<double>.Shared.Return(nextPnb);
            ArrayPool<int>.Shared.Return(groupNodes);
            ArrayPool<double>.Shared.Return(groupPb);
            ArrayPool<double>.Shared.Return(groupPnb);
            ArrayPool<int>.Shared.Return(bestGroups);
            ArrayPool<double>.Shared.Return(bestTotals);
        }
    }

    /// <summary>
    /// Keeps only the root, the surviving prefixes and their ancestors, renumbers them in creation order
    /// (a parent keeps a smaller id than its children), rebuilds the edge index and remaps the beam.
    /// </summary>
    private static void CompactPrefixTrie(
        List<int> nodeParent, List<int> nodeSymbol, Dictionary<long, int> edgeToNode, int[] beamNodes, int beamCount)
    {
        int count = nodeParent.Count;
        int[] remap = ArrayPool<int>.Shared.Rent(count);
        try
        {
            Array.Clear(remap, 0, count);
            const int Kept = 1;
            remap[0] = Kept;
            for (int b = 0; b < beamCount; b++)
            {
                for (int node = beamNodes[b]; node > 0 && remap[node] == 0; node = nodeParent[node])
                {
                    remap[node] = Kept;
                }
            }

            edgeToNode.Clear();
            int next = 1;
            for (int node = 1; node < count; node++)
            {
                if (remap[node] == 0)
                {
                    remap[node] = -1;
                    continue;
                }

                int id = next++;
                remap[node] = id;
                int parent = nodeParent[node] == 0 ? 0 : remap[nodeParent[node]];
                int symbol = nodeSymbol[node];
                nodeParent[id] = parent;
                nodeSymbol[id] = symbol;
                edgeToNode[((long)parent << 32) | (uint)symbol] = id;
            }

            nodeParent.RemoveRange(next, count - next);
            nodeSymbol.RemoveRange(next, count - next);
            for (int b = 0; b < beamCount; b++)
            {
                beamNodes[b] = beamNodes[b] == 0 ? 0 : remap[beamNodes[b]];
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(remap);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ClampFloor(double v, double logZero, bool isDouble)
    {
        if (v < logZero) v = logZero;
        return isDouble ? v : (float)v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double LogAddExpClamped(double a, double b, double logZero, bool isDouble)
    {
        if (a <= logZero) return b;
        if (b <= logZero) return a;
        double m = a >= b ? a : b;
        double diff = a >= b ? b - a : a - b;
        double r = m + Math.Log(1.0 + Math.Exp(diff));
        return isDouble ? r : (float)r;
    }
}

using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ContinualLearning.Interfaces;
using AiDotNet.ContinualLearning.Memory;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ContinualLearning;

/// <summary>
/// Regression tests for issue #2977: replay sampling distributions of <see cref="ExperienceReplayBuffer{T, TInput, TOutput}"/>,
/// priority preservation across evictions, and <c>ExpressionTree.Predict</c> on a single vector.
/// Reference inclusion probabilities come from an exact enumeration of successive weighted draws without replacement.
/// </summary>
public class ExperienceReplayBufferSamplingTests
{
    // Input = { task, position within the task }, so a sampled point identifies its task and item.
    private sealed class TaskDataset : IDataset<double, double[], double[]>
    {
        private readonly List<double[]> _inputs;
        private readonly List<double[]> _outputs;

        public TaskDataset(int task, int count)
        {
            _inputs = Enumerable.Range(0, count).Select(i => new[] { (double)task, i }).ToList();
            _outputs = Enumerable.Range(0, count).Select(i => new[] { (double)task }).ToList();
        }

        private TaskDataset(List<double[]> inputs, List<double[]> outputs)
        {
            _inputs = inputs;
            _outputs = outputs;
        }

        public int Count => _inputs.Count;
        public IReadOnlyList<double[]> Inputs => _inputs;
        public IReadOnlyList<double[]> Outputs => _outputs;
        public bool HasLabels => true;
        public double[] GetInput(int index) => _inputs[index];
        public double[] GetOutput(int index) => _outputs[index];
        public (double[] Input, double[] Output) GetSample(int index) => (_inputs[index], _outputs[index]);
        public IDataset<double, double[], double[]> Subset(int[] indices) =>
            new TaskDataset(indices.Select(i => _inputs[i]).ToList(), indices.Select(i => _outputs[i]).ToList());
        public IDataset<double, double[], double[]> Except(int[] indices)
        {
            var exclude = new HashSet<int>(indices);
            return Subset(Enumerable.Range(0, Count).Where(i => !exclude.Contains(i)).ToArray());
        }
        public IDataset<double, double[], double[]> Merge(IDataset<double, double[], double[]> other) =>
            throw new NotSupportedException();
        public IDataset<double, double[], double[]> AddSamples(double[][] inputs, double[][] outputs) =>
            throw new NotSupportedException();
        public IDataset<double, double[], double[]> RemoveSamples(int[] indices) => Except(indices);
        public IDataset<double, double[], double[]> UpdateLabels(int[] indices, double[][] labels) =>
            throw new NotSupportedException();
        public IDataset<double, double[], double[]> Shuffle(Random? random = null) => Clone();
        public (IDataset<double, double[], double[]> Train, IDataset<double, double[], double[]> Test) Split(
            double trainRatio = 0.8, Random? random = null) => throw new NotSupportedException();
        public int[] GetIndices() => Enumerable.Range(0, Count).ToArray();
        public IDataset<double, double[], double[]> Clone() =>
            new TaskDataset(new List<double[]>(_inputs), new List<double[]>(_outputs));
    }

    private static double[] InclusionFrequencies(ExperienceReplayBuffer<double, double[], double[]> buffer, int items, int batch, int draws)
    {
        var hits = new int[items];
        for (int d = 0; d < draws; d++)
        {
            var sample = buffer.SampleBatch(batch);
            Assert.Equal(batch, sample.Count);
            Assert.Equal(batch, sample.Select(p => (int)p.Input[1]).Distinct().Count());
            foreach (var p in sample) hits[(int)p.Input[1]]++;
        }
        return hits.Select(h => (double)h / draws).ToArray();
    }

    [Theory]
    [InlineData(1, 850, 1150)]
    [InlineData(2, 1850, 2150)]
    public void TaskBalanced_BatchSmallerThanTaskCount_SamplesEveryTaskEqually(int batch, int min, int max)
    {
        var buffer = new ExperienceReplayBuffer<double, double[], double[]>(300,
            MemorySamplingStrategy.Reservoir, ReplaySamplingStrategy.TaskBalanced, seed: 1);
        for (int task = 0; task < 3; task++)
            buffer.AddTaskExamples(new TaskDataset(task, 100), task, 100);

        var counts = new int[3];
        for (int d = 0; d < 3000; d++)
        {
            var sample = buffer.SampleBatch(batch);
            Assert.Equal(batch, sample.Count);
            foreach (var p in sample) counts[p.TaskId]++;
        }

        // Expected 3000 * batch / 3 per task (1000 for batch 1, 2000 for batch 2).
        Assert.All(counts, c => Assert.InRange(c, min, max));
    }

    [Fact]
    public void PriorityBased_BatchOfTwo_MatchesSuccessiveDrawsWithoutReplacement()
    {
        var buffer = new ExperienceReplayBuffer<double, double[], double[]>(6,
            MemorySamplingStrategy.Reservoir, ReplaySamplingStrategy.PriorityBased, seed: 3);
        buffer.AddTaskExamples(new TaskDataset(0, 6), 0, 6);
        buffer.UpdatePriority(0, 100);

        var freq = InclusionFrequencies(buffer, 6, 2, 20000);

        // Exact for p = [100, 1, 1, 1, 1, 1]: [0.9982, 0.2004 x 5]. The old roulette gave item 1 about 0.925.
        Assert.InRange(freq[0], 0.988, 1.0);
        for (int i = 1; i < 6; i++)
            Assert.InRange(freq[i], 0.2004 - 0.03, 0.2004 + 0.03);
    }

    [Fact]
    public void PriorityBased_DominantPriority_LeavesTheRestTheirShare()
    {
        // p = [1e16, 1, 1, 2], batch 2: item 0 is always drawn first, then the second draw is over [1, 1, 2], so items
        // 1, 2, 3 are included with probability 1/4, 1/4, 1/2. Subtracting 1e16 from the running total left 2 instead of
        // 4 and gave item 3 no chance.
        var buffer = new ExperienceReplayBuffer<double, double[], double[]>(4,
            MemorySamplingStrategy.Reservoir, ReplaySamplingStrategy.PriorityBased, seed: 5);
        buffer.AddTaskExamples(new TaskDataset(0, 4), 0, 4);
        buffer.UpdatePriority(0, 1e16);
        buffer.UpdatePriority(1, 1);
        buffer.UpdatePriority(2, 1);
        buffer.UpdatePriority(3, 2);

        var freq = InclusionFrequencies(buffer, 4, 2, 20000);

        Assert.InRange(freq[0], 0.999, 1.0);
        Assert.InRange(freq[1], 0.22, 0.28);
        Assert.InRange(freq[2], 0.22, 0.28);
        Assert.InRange(freq[3], 0.47, 0.53);
    }

    [Fact]
    public void RecencyWeighted_BatchOfTwo_MatchesSuccessiveDrawsWithoutReplacement()
    {
        // Recency weight of buffer index i is i + 1, so six items of one task carry w = 1..6.
        var buffer = new ExperienceReplayBuffer<double, double[], double[]>(6,
            MemorySamplingStrategy.Reservoir, ReplaySamplingStrategy.RecencyWeighted, seed: 3);
        buffer.AddTaskExamples(new TaskDataset(0, 6), 0, 6);

        var freq = InclusionFrequencies(buffer, 6, 2, 20000);

        double[] exact = { 0.1057, 0.2061, 0.3004, 0.3875, 0.4660, 0.5342 };
        for (int i = 0; i < 6; i++)
            Assert.InRange(freq[i], exact[i] - 0.02, exact[i] + 0.02);
    }

    [Fact]
    public void Eviction_KeepsSurvivingPriorities()
    {
        var buffer = new ExperienceReplayBuffer<double, double[], double[]>(10,
            MemorySamplingStrategy.Reservoir, ReplaySamplingStrategy.PriorityBased, seed: 3);
        buffer.AddTaskExamples(new TaskDataset(0, 10), 0, 10);
        for (int i = 0; i < 10; i++) buffer.UpdatePriority(i, 5.0);
        Assert.Equal(5.0, buffer.GetStatistics().AveragePriority, 12);

        // Evicts 4 task-0 points: 6 survivors keep priority 5, the 4 new points get the default 1.
        buffer.AddTaskExamples(new TaskDataset(1, 4), 1, 4);

        Assert.Equal(10, buffer.Count);
        Assert.Equal((6 * 5.0 + 4 * 1.0) / 10, buffer.GetStatistics().AveragePriority, 12);
    }

    [Fact]
    public void RemoveTask_KeepsRemainingPriorities()
    {
        var buffer = new ExperienceReplayBuffer<double, double[], double[]>(10,
            MemorySamplingStrategy.Reservoir, ReplaySamplingStrategy.PriorityBased, seed: 3);
        buffer.AddTaskExamples(new TaskDataset(0, 5), 0, 5);
        buffer.AddTaskExamples(new TaskDataset(1, 5), 1, 5);
        for (int i = 0; i < 10; i++) buffer.UpdatePriority(i, 7.0);

        buffer.RemoveTask(0);

        Assert.Equal(5, buffer.Count);
        Assert.Equal(7.0, buffer.GetStatistics().AveragePriority, 12);
    }

    [Fact]
    public void ExpressionTree_PredictVector_EvaluatesSingleRow()
    {
        var tree = new ExpressionTree<double, Vector<double>, double>(ExpressionNodeType.Variable, 0);
        var x = new Vector<double>(new[] { 4.0 });

        Assert.Equal(tree.Evaluate(x), tree.Predict(x));
        Assert.Equal(4.0, tree.Predict(x));
    }

    [Fact]
    public void ExpressionTree_PredictVector_ValidatesAgainstTheCurrentTree()
    {
        // A tree that used x[5] required 6 features; after SetValue(0) it uses x[0] only, so a one-element vector
        // must be accepted (the required width was cached and went stale).
        var tree = new ExpressionTree<double, Vector<double>, double>(ExpressionNodeType.Variable, 5);
        var wide = new Vector<double>(new[] { 0.0, 0.0, 0.0, 0.0, 0.0, 7.0 });
        Assert.Equal(7.0, tree.Predict(wide));
        Assert.Equal(6, tree.RequiredFeatureCount);

        tree.SetValue(0);
        Assert.Equal(1, tree.RequiredFeatureCount);
        Assert.Equal(4.0, tree.Predict(new Vector<double>(new[] { 4.0 })));
    }
}

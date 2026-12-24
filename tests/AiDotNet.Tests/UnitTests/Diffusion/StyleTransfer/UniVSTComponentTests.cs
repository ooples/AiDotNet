using System;
using System.Collections.Generic;
using AiDotNet.Diffusion.StyleTransfer;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.StyleTransfer;

/// <summary>
/// Verifies UniVST's three components against the paper (Song, Lin, Zhan, Yan, Cao, Ji,
/// "UniVST: A Unified Framework for Training-free Localized Video Style Transfer",
/// arXiv:2410.20084, TPAMI 2025).
/// </summary>
/// <remarks>
/// Each test targets a way the method gets flattened in practice — a single global mask instead of
/// per-frame propagation, nearest-neighbour instead of a k-way majority, a constant blend instead of
/// the beta ramp, latent-only AdaIN, averaging without warping — rather than merely calling the code.
/// UniVST is TRAINING-FREE, so there is no loss to test: any loss here would be an invention.
/// </remarks>
public class UniVSTComponentTests
{
    private static Tensor<double> Features(int h, int w, int c, Func<int, int, int, double> value)
    {
        var t = new Tensor<double>(new[] { h, w, c });
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int k = 0; k < c; k++)
                    t[(((y * w) + x) * c) + k] = value(y, x, k);
        return t;
    }

    private static Tensor<double> Mask(int h, int w, Func<int, int, double> value)
    {
        var t = new Tensor<double>(new[] { h, w });
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                t[(y * w) + x] = value(y, x);
        return t;
    }

    // ------------------------------------------------------------ mask propagation

    [Fact]
    public void AnchorsAreTheFirstFramePlusTheNinePrecedingFrames()
    {
        // "first frame + previous 9". Frame 0 stays pinned no matter how far we advance; dropping it
        // in favour of a purely local chain is what makes a propagated mask drift.
        var prop = new UniVSTMaskPropagation<double>(anchorHistory: 9, seed: 1);

        var at15 = prop.SelectAnchorFrames(15);
        Assert.Contains(0, at15);
        Assert.Equal(10, at15.Count);             // frame 0 plus frames 6..14
        Assert.Contains(6, at15);
        Assert.Contains(14, at15);
        Assert.DoesNotContain(5, at15);
        Assert.DoesNotContain(15, at15);          // never itself

        // Early frames simply have fewer anchors, with no duplicate of frame 0.
        Assert.Equal(new[] { 0 }, prop.SelectAnchorFrames(1));
        Assert.Empty(prop.SelectAnchorFrames(0));
    }

    [Fact]
    public void IdenticalFeaturesPropagateTheMaskUnchanged()
    {
        // The soundness floor: if every frame looks identical, correspondence is the identity and the
        // mask must survive verbatim. A propagator that erodes or grows the region fails here.
        //
        // The features put foreground and background on two clearly separated directions, which is
        // what a k-way MAJORITY vote requires and what real inversion features supply — points inside
        // a region resemble each other. Feature vectors that were near-identical everywhere would make
        // the k neighbours of a foreground point mostly background, and the vote would (correctly)
        // flip it; that would be testing the fixture, not the propagator.
        const int h = 6, w = 6, c = 3;
        bool IsFg(int y, int x) => y >= 2 && y <= 3 && x >= 2 && x <= 3;

        // Third channel carries a small unique per-point offset so points are still distinguishable
        // within a region, without moving them off their region's direction.
        var frame = Features(h, w, c, (y, x, k) => k switch
        {
            0 => IsFg(y, x) ? 1.0 : 0.0,
            1 => IsFg(y, x) ? 0.0 : 1.0,
            _ => 0.01 * ((y * w) + x),
        });

        var frames = new List<Tensor<double>> { frame, frame, frame };
        var mask = Mask(h, w, (y, x) => IsFg(y, x) ? 1.0 : 0.0);

        var masks = new UniVSTMaskPropagation<double>(neighbors: 3, downsampleRate: 1.0, seed: 7)
            .Propagate(frames, mask);

        Assert.Equal(3, masks.Count);
        for (int f = 0; f < masks.Count; f++)
            for (int p = 0; p < h * w; p++)
                Assert.Equal(mask[p], masks[f][p], 10);
    }

    [Fact]
    public void PropagationFollowsCorrespondenceWhenContentMoves()
    {
        // The whole point is tracking WITHOUT a tracking model. Frame 1 is frame 0 shifted one column
        // right, so the foreground must move with it. A propagator that just copies frame 0's mask
        // (a single global mask) leaves the region behind and fails.
        const int h = 5, w = 5, c = 6;

        // A distinctive per-column signature so a column matches only its own shifted copy.
        double Sig(int x, int k) => Math.Sin((x * 2.0) + 1.0 + (k * 0.5)) * (1.0 + x);

        var f0 = Features(h, w, c, (y, x, k) => Sig(x, k));
        var f1 = Features(h, w, c, (y, x, k) => Sig(x - 1, k));   // shifted right by one column
        var mask0 = Mask(h, w, (y, x) => x == 1 ? 1.0 : 0.0);      // foreground = column 1

        var masks = new UniVSTMaskPropagation<double>(neighbors: 3, downsampleRate: 1.0, seed: 11)
            .Propagate(new List<Tensor<double>> { f0, f1 }, mask0);

        int col2 = 0, col1 = 0;
        for (int y = 0; y < h; y++)
        {
            if (masks[1][(y * w) + 2] > 0.5) col2++;
            if (masks[1][(y * w) + 1] > 0.5) col1++;
        }

        Assert.True(col2 > col1,
            $"Foreground should have followed the shift into column 2; got col2={col2} col1={col1}.");
    }

    [Fact]
    public void PropagationRejectsMismatchedFrameShapes()
    {
        var a = Features(4, 4, 2, (y, x, k) => 1.0);
        var b = Features(3, 3, 2, (y, x, k) => 1.0);
        var mask = Mask(4, 4, (y, x) => 0.0);

        Assert.Throws<ArgumentException>(() =>
            new UniVSTMaskPropagation<double>(seed: 1).Propagate(new List<Tensor<double>> { a, b }, mask));
    }

    [Fact]
    public void PropagationRejectsAMaskThatDoesNotMatchTheFeatureResolution()
    {
        var a = Features(4, 4, 2, (y, x, k) => 1.0);
        var wrong = Mask(2, 2, (y, x) => 1.0);

        Assert.Throws<ArgumentException>(() =>
            new UniVSTMaskPropagation<double>(seed: 1).Propagate(new List<Tensor<double>> { a }, wrong));
    }

    [Fact]
    public void PropagationRejectsNonSpatialFeatureRank()
    {
        var flat = new Tensor<double>(new[] { 8 });
        var mask = Mask(2, 2, (y, x) => 0.0);
        Assert.Throws<ArgumentException>(() =>
            new UniVSTMaskPropagation<double>(seed: 1).Propagate(new List<Tensor<double>> { flat }, mask));
    }

    [Fact]
    public void PropagationRejectsInvalidHyperparameters()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new UniVSTMaskPropagation<double>(neighbors: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new UniVSTMaskPropagation<double>(anchorHistory: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new UniVSTMaskPropagation<double>(downsampleRate: 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new UniVSTMaskPropagation<double>(downsampleRate: 1.5));
    }

    // ------------------------------------------------------------ AdaIN stylization

    [Fact]
    public void AdaInGivesTheContentTheStylesPerChannelStatistics()
    {
        // AdaIN's definition: after the transform, each channel carries the STYLE's mean and standard
        // deviation. This is the assertion that pins the formula rather than a rescaling that merely
        // looks similar.
        const int c = 2, n = 8;
        var content = new Tensor<double>(new[] { c, n });
        var style = new Tensor<double>(new[] { c, n });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        for (int i = 0; i < c * n; i++) content[i] = rng.NextDouble() * 3.0;
        for (int i = 0; i < c * n; i++) style[i] = (rng.NextDouble() * 10.0) - 5.0;

        var result = new UniVSTAdaInStylization<double>().AdaIn(content, style);

        for (int ch = 0; ch < c; ch++)
        {
            (double m, double s) = MeanStd(result, ch * n, n);
            (double sm, double ss) = MeanStd(style, ch * n, n);
            Assert.Equal(sm, m, 6);
            Assert.Equal(ss, s, 6);
        }
    }

    [Fact]
    public void AdaInIsPerChannelNotGlobal()
    {
        // Two channels with deliberately different style statistics. A single global mean/variance
        // would land both channels on the same numbers and lose the colour relationships that carry
        // the style.
        const int n = 6;
        var content = new Tensor<double>(new[] { 2, n });
        var style = new Tensor<double>(new[] { 2, n });
        for (int i = 0; i < n; i++)
        {
            content[i] = i;
            content[n + i] = i * 2.0;
            style[i] = 100.0 + i;          // channel 0: mean ~102.5
            style[n + i] = -50.0 + (i * 0.1); // channel 1: mean ~ -49.75
        }

        var result = new UniVSTAdaInStylization<double>().AdaIn(content, style);

        (double m0, _) = MeanStd(result, 0, n);
        (double m1, _) = MeanStd(result, n, n);
        Assert.True(m0 > 50.0, $"Channel 0 should take its own style mean; got {m0}.");
        Assert.True(m1 < 0.0, $"Channel 1 should take its own style mean; got {m1}.");
    }

    [Fact]
    public void AdaInLeavesAConstantChannelFiniteRatherThanDividingByZero()
    {
        var content = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < 4; i++) content[i] = 2.0;      // zero variance
        var style = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < 4; i++) style[i] = i;

        var result = new UniVSTAdaInStylization<double>().AdaIn(content, style);
        for (int i = 0; i < 4; i++)
            Assert.False(double.IsNaN(result[i]) || double.IsInfinity(result[i]),
                $"Constant channel produced a non-finite value at {i}: {result[i]}.");
    }

    [Fact]
    public void AdaInRejectsMismatchedChannelCounts()
    {
        var a = new Tensor<double>(new[] { 2, 3 });
        var b = new Tensor<double>(new[] { 3, 3 });
        Assert.Throws<ArgumentException>(() => new UniVSTAdaInStylization<double>().AdaIn(a, b));
    }

    [Fact]
    public void BetaRampsLinearlyFromOneTenthToNineTenths()
    {
        // beta_tau2 = 0.1 at 0.4T rising to beta_tau3 = 0.9 at 1.0T, linearly. A constant blend is
        // the obvious simplification and it removes the schedule the paper relies on.
        var s = new UniVSTAdaInStylization<double>();

        Assert.Equal(0.1, s.BetaAt(0.4), 10);
        Assert.Equal(0.9, s.BetaAt(1.0), 10);
        Assert.Equal(0.5, s.BetaAt(0.7), 10);   // midpoint of [0.4, 1.0]

        // Clamped, not extrapolated: outside the ramp beta must not run past its endpoints.
        Assert.Equal(0.1, s.BetaAt(0.0), 10);
        Assert.Equal(0.1, s.BetaAt(0.2), 10);
        Assert.Equal(0.9, s.BetaAt(1.5), 10);

        // Monotone increasing across the ramp.
        double prev = -1.0;
        for (double f = 0.4; f <= 1.0001; f += 0.05)
        {
            double b = s.BetaAt(f);
            Assert.True(b >= prev, $"beta must not decrease across the ramp; {b} < {prev} at {f}.");
            prev = b;
        }
    }

    [Fact]
    public void LatentAdaInAppliesOnlyInItsNarrowLateWindow()
    {
        // [0.1T, 0.2T]. Applying latent AdaIN across the whole trajectory overwhelms content
        // structure, so the narrowness is the design.
        var s = new UniVSTAdaInStylization<double>();
        Assert.True(s.IsLatentAdaInActive(0.10));
        Assert.True(s.IsLatentAdaInActive(0.15));
        Assert.True(s.IsLatentAdaInActive(0.2));
        Assert.False(s.IsLatentAdaInActive(0.09));
        Assert.False(s.IsLatentAdaInActive(0.21));
        Assert.False(s.IsLatentAdaInActive(0.5));
    }

    [Fact]
    public void KeyValueWindowStartsAtFourTenthsAndRunsToT()
    {
        var s = new UniVSTAdaInStylization<double>();
        Assert.False(s.IsKeyValueAdaInActive(0.39));
        Assert.True(s.IsKeyValueAdaInActive(0.4));
        Assert.True(s.IsKeyValueAdaInActive(1.0));
    }

    [Fact]
    public void QueryBlendUsesGammaAndAppliesAtEveryTimestep()
    {
        // gamma = 0.35 on the EDIT query, so the content query keeps the larger share (0.65). Getting
        // the weights backwards would let the stylized branch stop attending to original structure.
        // Note there is no timestep argument at all: unlike the other two operations this one has no
        // window, and that asymmetry is deliberate.
        var edit = new Tensor<double>(new[] { 1, 2 });
        var content = new Tensor<double>(new[] { 1, 2 });
        edit[0] = 1.0; edit[1] = 1.0;
        content[0] = 0.0; content[1] = 0.0;

        var blended = new UniVSTAdaInStylization<double>().BlendQuery(edit, content);
        Assert.Equal(0.35, blended[0], 10);
        Assert.Equal(0.35, blended[1], 10);
    }

    [Fact]
    public void KeyValueBlendLeansOnRawStyleAtTheLowBetaEnd()
    {
        // K~ = beta * AdaIN(K_edit, K_style) + (1 - beta) * K_style. At beta -> 0 the result is the
        // RAW STYLE key/value, NOT the edit branch. Reading the complement as "the edit tensor" is an
        // easy misimplementation that inverts the early-timestep behaviour.
        var options = new UniVSTOptions<double> { BetaAtRampStart = 0.0, BetaAtRampEnd = 0.0 };
        var s = new UniVSTAdaInStylization<double>(options);

        var edit = new Tensor<double>(new[] { 1, 4 });
        var style = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < 4; i++) { edit[i] = i * 10.0; style[i] = 1.0 + i; }

        var result = s.BlendKeyValue(edit, style, 0.4);
        for (int i = 0; i < 4; i++)
            Assert.Equal(style[i], result[i], 8);
    }

    [Fact]
    public void MaskGatingKeepsContentOutsideAndEditedInside()
    {
        // Z = M * edited + (1 - M) * content. This is what makes the stylization LOCALIZED; without
        // it UniVST would restyle the whole frame like the methods it improves on.
        const int c = 2, h = 2, w = 2;
        var edited = new Tensor<double>(new[] { c, h, w });
        var content = new Tensor<double>(new[] { c, h, w });
        for (int i = 0; i < c * h * w; i++) { edited[i] = 9.0; content[i] = 1.0; }

        // Foreground only at (0,0), and the mask must broadcast across BOTH channels.
        var mask = Mask(h, w, (y, x) => (y == 0 && x == 0) ? 1.0 : 0.0);

        var result = new UniVSTAdaInStylization<double>().ApplyMask(edited, content, mask);

        for (int ch = 0; ch < c; ch++)
        {
            int o = ch * h * w;
            Assert.Equal(9.0, result[o + 0], 10);   // inside the mask
            Assert.Equal(1.0, result[o + 1], 10);   // outside
            Assert.Equal(1.0, result[o + 2], 10);
            Assert.Equal(1.0, result[o + 3], 10);
        }
    }

    [Fact]
    public void MaskGatingRejectsAMaskThatDoesNotTileTheLatent()
    {
        var edited = new Tensor<double>(new[] { 2, 2, 2 });
        var content = new Tensor<double>(new[] { 2, 2, 2 });
        var mask = new Tensor<double>(new[] { 3 });
        Assert.Throws<ArgumentException>(() =>
            new UniVSTAdaInStylization<double>().ApplyMask(edited, content, mask));
    }

    // ------------------------------------------------------------ consistent smoothing

    [Fact]
    public void SmoothingWindowIsClampedAtTheSequenceEndsNotWrapped()
    {
        // Wrapping would average the last frame into the first and invent motion across a cut.
        var sm = new UniVSTConsistentSmoothing<double>(new UniVSTOptions<double> { SmoothingHalfWindow = 2 });
        Assert.Equal(5, sm.WindowLength);

        Assert.Equal(new[] { 0, 1, 2 }, sm.WindowIndices(0, 8));           // no negative wrap
        Assert.Equal(new[] { 5, 6, 7 }, sm.WindowIndices(7, 8));           // no wrap to 0
        Assert.Equal(new[] { 2, 3, 4, 5, 6 }, sm.WindowIndices(4, 8));     // full 2m+1 in the middle
    }

    [Fact]
    public void SmoothingAveragesOverTheFramesActuallyContributed()
    {
        // At the ends the window is short. Dividing by the nominal 2m+1 there would pull those frames
        // toward zero and darken the start and end of every video.
        var sm = new UniVSTConsistentSmoothing<double>(new UniVSTOptions<double> { SmoothingHalfWindow = 1 });

        var frames = new List<Tensor<double>>();
        for (int i = 0; i < 3; i++)
        {
            var f = new Tensor<double>(new[] { 1, 1, 1 });
            f[0] = 6.0;                       // identical frames
            frames.Add(f);
        }

        // Identity flow, so warping is a no-op and the mean of identical frames must be the value
        // itself — at every position including the two ends.
        var zeroFlow = new Tensor<double>(new[] { 2, 1, 1 });
        var result = sm.SmoothSequence(frames, (i, j) => zeroFlow);

        Assert.Equal(3, result.Count);
        for (int i = 0; i < 3; i++)
            Assert.Equal(6.0, result[i][0], 8);
    }

    [Fact]
    public void SmoothingSkipsPairsWithNoFlowRatherThanTreatingThemAsAligned()
    {
        // A null flow means no correspondence was established. Substituting a zero field would average
        // in an UNALIGNED neighbour and reintroduce the ghosting this step exists to remove, so the
        // frame must pass through untouched when it has no usable neighbours.
        var sm = new UniVSTConsistentSmoothing<double>(new UniVSTOptions<double> { SmoothingHalfWindow = 1 });

        var frames = new List<Tensor<double>>();
        for (int i = 0; i < 3; i++)
        {
            var f = new Tensor<double>(new[] { 1, 1, 1 });
            f[0] = i == 1 ? 100.0 : 0.0;      // a spike in the middle frame only
            frames.Add(f);
        }

        var result = sm.SmoothSequence(frames, (i, j) => null);

        Assert.Equal(0.0, result[0][0], 8);
        Assert.Equal(100.0, result[1][0], 8);   // untouched, not pulled toward its neighbours
        Assert.Equal(0.0, result[2][0], 8);
    }

    [Fact]
    public void SmoothingAppliesOnlyInsideItsTimestepWindow()
    {
        var sm = new UniVSTConsistentSmoothing<double>();
        Assert.False(sm.IsActive(0.49));
        Assert.True(sm.IsActive(0.5));
        Assert.True(sm.IsActive(0.55));
        Assert.True(sm.IsActive(0.6));
        Assert.False(sm.IsActive(0.61));
    }

    [Fact]
    public void RefinedNoiseAndStepReproduceTheDdimUpdate()
    {
        // The correction re-enters through the NOISE, not by overwriting the latent, so the sampler's
        // own update rule still holds. Feeding back the exact x0 that generated z_t must therefore
        // return the standard DDIM step for z_{t-1}.
        const double alphaT = 0.36, alphaPrev = 0.64;
        var sm = new UniVSTConsistentSmoothing<double>();

        var x0 = new Tensor<double>(new[] { 1, 3 });
        var eps = new Tensor<double>(new[] { 1, 3 });
        for (int i = 0; i < 3; i++) { x0[i] = 0.5 * (i + 1); eps[i] = 0.25 - (0.1 * i); }

        // Build z_t exactly as the forward process would.
        var zt = new Tensor<double>(new[] { 1, 3 });
        for (int i = 0; i < 3; i++)
            zt[i] = (Math.Sqrt(alphaT) * x0[i]) + (Math.Sqrt(1.0 - alphaT) * eps[i]);

        var recovered = sm.RefineNoise(zt, x0, alphaT);
        for (int i = 0; i < 3; i++)
            Assert.Equal(eps[i], recovered[i], 8);   // epsilon solved back out

        var zPrev = sm.StepWithRefinedNoise(x0, recovered, alphaPrev);
        for (int i = 0; i < 3; i++)
        {
            double expected = (Math.Sqrt(alphaPrev) * x0[i]) + (Math.Sqrt(1.0 - alphaPrev) * eps[i]);
            Assert.Equal(expected, zPrev[i], 8);
        }
    }

    [Fact]
    public void RefineNoiseRejectsAnOutOfRangeAlpha()
    {
        var sm = new UniVSTConsistentSmoothing<double>();
        var a = new Tensor<double>(new[] { 1, 1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => sm.RefineNoise(a, a, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => sm.RefineNoise(a, a, 1.5));
    }

    [Fact]
    public void RefineNoiseIsZeroWhenNoNoiseRemains()
    {
        // alpha-bar == 1 is t = 0: there is no noise component left to solve for, so the residual is
        // zero rather than a division by zero.
        var sm = new UniVSTConsistentSmoothing<double>();
        var zt = new Tensor<double>(new[] { 1, 2 });
        var x0 = new Tensor<double>(new[] { 1, 2 });
        zt[0] = 3.0; zt[1] = 4.0; x0[0] = 3.0; x0[1] = 4.0;

        var eps = sm.RefineNoise(zt, x0, 1.0);
        Assert.Equal(0.0, eps[0], 10);
        Assert.Equal(0.0, eps[1], 10);
    }

    // ------------------------------------------------------------ options

    [Fact]
    public void OptionsDefaultsAreThePapersPublishedValues()
    {
        var o = new UniVSTOptions<double>();
        Assert.Equal(50, o.DdimSteps);
        Assert.Equal(16, o.NumFrames);
        Assert.Equal(0.4, o.MaskFeatureTimestepFraction, 10);
        Assert.Equal(2, o.MaskFeatureUpBlockIndex);
        Assert.Equal(15, o.MaskMatchNeighbors);
        Assert.Equal(9, o.MaskAnchorHistory);
        Assert.Equal(0.3, o.MaskDownsampleRate, 10);
        Assert.Equal(0.10, o.LatentAdaInStartFraction, 10);
        Assert.Equal(0.2, o.LatentAdaInEndFraction, 10);
        Assert.Equal(0.35, o.QueryBlendGamma, 10);
        Assert.Equal(0.4, o.KeyValueAdaInStartFraction, 10);
        Assert.Equal(1.0, o.KeyValueAdaInEndFraction, 10);
        Assert.Equal(0.1, o.BetaAtRampStart, 10);
        Assert.Equal(0.9, o.BetaAtRampEnd, 10);
        Assert.Equal(0.5, o.SmoothingStartFraction, 10);
        Assert.Equal(0.6, o.SmoothingEndFraction, 10);
        o.Validate();
    }

    [Fact]
    public void OptionsRejectAnInvertedInterval()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new UniVSTOptions<double> { LatentAdaInStartFraction = 0.5, LatentAdaInEndFraction = 0.2 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new UniVSTOptions<double> { SmoothingStartFraction = 0.9, SmoothingEndFraction = 0.1 }.Validate());
    }

    [Fact]
    public void OptionsRejectFractionsOutsideTheUnitInterval()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new UniVSTOptions<double> { MaskFeatureTimestepFraction = 1.4 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new UniVSTOptions<double> { QueryBlendGamma = -0.1 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new UniVSTOptions<double> { DdimSteps = 0 }.Validate());
    }

    [Fact]
    public void AdaIn_Half_LargeActivationsKeepTheirStatistics()
    {
        // Centred values of +-300 square to 90,000, past Half's 65,504: a squared deviation would be infinite and
        // the scale sigma(y) / sigma(x) zero, collapsing the output to the style mean.
        var content = HalfTensor(new[] { 1, 4 }, 300.0, -300.0, 100.0, -100.0);
        var style = HalfTensor(new[] { 1, 4 }, 1.0, 2.0, 3.0, 4.0);

        var result = new UniVSTAdaInStylization<Half>().AdaIn(content, style);

        // mu(x) = 0, sigma(x) = sqrt(50000); mu(y) = 2.5, sigma(y) = sqrt(1.25): x * sigma(y) / sigma(x) + 2.5.
        double scale = Math.Sqrt(1.25) / Math.Sqrt(50000.0);
        var expected = new[] { (300.0 * scale) + 2.5, (-300.0 * scale) + 2.5, (100.0 * scale) + 2.5, (-100.0 * scale) + 2.5 };
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], HalfOps.ToDouble(result[i]), tolerance: 1e-2);
    }

    [Fact]
    public void AdaIn_Half_ChannelLongerThan2048KeepsItsMeanAndDeviation()
    {
        // 2048 ones then 2048 threes: mu = 2, sigma = 1. A Half running sum is 2048 after the ones and then rounds
        // every +3 up to +4, so a mean reduced in Half came out as 2.5 and the deviation as about 1.06.
        const int count = 4096;
        var values = new double[count];
        for (int i = 0; i < count; i++)
            values[i] = i < count / 2 ? 1.0 : 3.0;
        var content = HalfTensor(new[] { 1, count }, values);
        var style = HalfTensor(new[] { 1, 2 }, -1.0, 1.0);

        var result = new UniVSTAdaInStylization<Half>().AdaIn(content, style);

        // mu(y) = 0, sigma(y) = 1: (x - 2) / (1 + 1e-8), i.e. -1 and +1, both exact in Half.
        for (int i = 0; i < count; i++)
            Assert.Equal(i < count / 2 ? -1.0 : 1.0, HalfOps.ToDouble(result[i]), tolerance: 1e-3);
    }

    [Fact]
    public void MaskPropagation_Half_NormalizesRowsWhoseSquaredNormOverflows()
    {
        // 256 channels of magnitude 20: the squared norm 102,400 overflows Half, which used to zero the whole row.
        const int channels = 256;
        var values = new double[2 * channels];
        for (int c = 0; c < channels; c++)
        {
            values[c] = c % 2 == 0 ? 20.0 : -20.0;
            values[channels + c] = c < channels / 2 ? 30.0 : 0.0;
        }

        var rows = UniVSTMaskPropagation<Half>.NormalizeRows(HalfTensor(new[] { 1, 2, channels }, values), 2, channels);

        for (int c = 0; c < channels; c++)
        {
            Assert.Equal((c % 2 == 0 ? 1.0 : -1.0) / Math.Sqrt(channels), HalfOps.ToDouble(rows[c]), tolerance: 1e-3);
            Assert.Equal(c < channels / 2 ? 1.0 / Math.Sqrt(channels / 2) : 0.0, HalfOps.ToDouble(rows[channels + c]), tolerance: 1e-3);
        }
    }

    [Fact]
    public void MaskPropagation_Half_RowWiderThan2048ChannelsKeepsUnitNorm()
    {
        // 4096 equal channels: each normalized entry is 1 / sqrt(4096) = 1 / 64. A Half running sum of the
        // squares stalls at 2048, which gave the norm sqrt(2048) and the entries 0.0221 instead.
        const int channels = 4096;
        var values = new double[channels];
        for (int c = 0; c < channels; c++)
            values[c] = 1.0;

        var rows = UniVSTMaskPropagation<Half>.NormalizeRows(HalfTensor(new[] { 1, 1, channels }, values), 1, channels);

        for (int c = 0; c < channels; c++)
            Assert.Equal(1.0 / 64.0, HalfOps.ToDouble(rows[c]), tolerance: 1e-6);
    }

    [Theory]
    [InlineData(1L)]
    [InlineData(200L)]
    public void MaskPropagation_BlockedVoteMatchesTheSingleBlockVote(long blockElements)
    {
        // Voting the query points in row blocks bounds the [points, anchors] grids; every point's vote depends
        // only on its own row, so any block size must reproduce the single-block masks exactly.
        const int h = 8, w = 8, c = 4;
        var frames = new List<Tensor<double>>();
        for (int f = 0; f < 4; f++)
        {
            int shift = f;
            frames.Add(Features(h, w, c, (y, x, k) => Math.Sin((0.7 * (x + shift)) + (1.3 * y) + (2.1 * k)) + (k == 0 && x >= 4 ? 1.0 : 0.0)));
        }
        var mask = Mask(h, w, (y, x) => x >= 4 ? 1.0 : 0.0);

        var single = new UniVSTMaskPropagation<double>(neighbors: 5, downsampleRate: 0.5, seed: 3)
            .Propagate(frames, mask);
        var blocked = new UniVSTMaskPropagation<double>(neighbors: 5, downsampleRate: 0.5, seed: 3)
        {
            SimilarityBlockElements = blockElements
        }.Propagate(frames, mask);

        Assert.Equal(single.Count, blocked.Count);
        for (int f = 0; f < single.Count; f++)
            for (int p = 0; p < h * w; p++)
                Assert.Equal(single[f][p], blocked[f][p]);
    }

    private static readonly AiDotNet.Tensors.Interfaces.INumericOperations<Half> HalfOps =
        AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>();

    private static Tensor<Half> HalfTensor(int[] shape, params double[] values)
    {
        var data = new Half[values.Length];
        for (int i = 0; i < values.Length; i++) data[i] = HalfOps.FromDouble(values[i]);
        return new Tensor<Half>(shape, new Vector<Half>(data));
    }

    private static (double Mean, double Std) MeanStd(Tensor<double> t, int offset, int count)
    {
        double mean = 0.0;
        for (int i = 0; i < count; i++) mean += t[offset + i];
        mean /= count;
        double var = 0.0;
        for (int i = 0; i < count; i++)
        {
            double d = t[offset + i] - mean;
            var += d * d;
        }
        return (mean, Math.Sqrt(var / count));
    }

    // ------------------------------------------------------------ mask propagation from a video

    private sealed class RecordingPredictor : AiDotNet.Diffusion.NoisePredictors.UNetNoisePredictor<double>
    {
        public RecordingPredictor() : base(
            inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2, 2 },
            numResBlocks: 1, attentionResolutions: Array.Empty<int>(), contextDim: 16, seed: 42) { }

        public List<(int Timestep, int Level)> Extractions { get; } = new();

        internal override (Tensor<double> Noise, Tensor<double> Features) PredictNoiseWithDecoderFeatures(
            Tensor<double> noisySample, int timestep, Tensor<double>? conditioning, int level)
        {
            Extractions.Add((timestep, level));
            return base.PredictNoiseWithDecoderFeatures(noisySample, timestep, conditioning, level);
        }
    }

    private static UniVSTModel<double> SmallModel(UniVSTOptions<double> options, RecordingPredictor? predictor = null) => new(
        options: options,
        predictor: predictor ?? new RecordingPredictor(),
        vae: new AiDotNet.Diffusion.VAE.StandardVAE<double>(
            inputChannels: 3, latentChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
            numResBlocksPerLevel: 1, seed: 42),
        seed: 42);

    private static UniVSTOptions<double> FewSteps() => new()
    {
        DdimSteps = 4, MaskFeatureTimestepFraction = 0.25, MaskDownsampleRate = 1.0, MaskMatchNeighbors = 1, NumFrames = 2,
    };

    // The same still picture in every frame: a bright square on a textured ground.
    private static (Tensor<double> Frames, Tensor<double> Mask) StillVideo(int frames)
    {
        const int size = 16;
        var video = new Tensor<double>(new[] { frames, 3, size, size });
        var mask = new Tensor<double>(new[] { size, size });
        for (int row = 0; row < size; row++)
            for (int column = 0; column < size; column++)
            {
                bool inside = row >= 4 && row < 12 && column >= 4 && column < 12;
                mask[row, column] = inside ? 1 : 0;
                for (int frame = 0; frame < frames; frame++)
                    for (int channel = 0; channel < 3; channel++)
                        video[frame, channel, row, column] = (inside ? 0.8 : -0.6) + (0.15 * Math.Sin((row * 1.3) + (column * 2.1) + channel));
            }

        return (video, mask);
    }

    [Fact]
    public void PropagateMask_KeepsTheRegionOfAVideoThatStandsStill()
    {
        var (frames, mask) = StillVideo(3);
        var masks = SmallModel(FewSteps()).PropagateMask(frames, mask);
        Assert.Equal(new[] { 3, 16, 16 }, masks.Shape.ToArray());
        // Every point's nearest neighbour is itself in the first frame, so the region stays, up to resizing at its edge.
        for (int frame = 0; frame < 3; frame++)
        {
            Assert.Equal(1.0, masks[frame, 7, 7]);
            Assert.Equal(1.0, masks[frame, 8, 8]);
            Assert.Equal(0.0, masks[frame, 0, 0]);
            Assert.Equal(0.0, masks[frame, 15, 15]);
        }
    }

    [Theory]
    [InlineData(0.0, 0, 0)]
    [InlineData(0.0, 0, 1)]
    [InlineData(0.25, 0, 1)]
    [InlineData(0.25, 0, 2)]
    [InlineData(0.5, 1, 1)]
    [InlineData(1.0, 3, 0)]
    [InlineData(1.0, 3, 2)]
    public void PropagateMask_ExtractsTheConfiguredStepAndDecoderLevel(double fraction, int step, int level)
    {
        var (frames, mask) = StillVideo(2);
        var options = FewSteps();
        options.MaskFeatureTimestepFraction = fraction;
        options.MaskFeatureUpBlockIndex = level;
        var predictor = new RecordingPredictor();
        using var model = SmallModel(options, predictor);

        model.Scheduler.SetTimesteps(options.DdimSteps + 1);
        var before = (int[])model.Scheduler.Timesteps.Clone();
        model.PropagateMask(frames, mask);
        Assert.Equal(before, model.Scheduler.Timesteps);

        // The scheduler lists the noisiest step first. UniVST inversion starts at the clean end.
        var inversion = new DDIMScheduler<double>(model.Scheduler.Config);
        inversion.SetTimesteps(options.DdimSteps);
        var schedule = inversion.Timesteps;
        Assert.Equal(options.DdimSteps, schedule.Length);
        Assert.Equal((schedule[schedule.Length - 1 - step], level), Assert.Single(predictor.Extractions));
        if (fraction > 0.0) Assert.Equal(fraction, model.TimestepFraction(step));
    }

    [Fact]
    public void PropagateMask_ReadsTheLevelTheStepAndTheBatchSize()
    {
        var (frames, mask) = StillVideo(3);
        var options = FewSteps();
        options.MaskFeatureUpBlockIndex = 3;
        Assert.Throws<ArgumentOutOfRangeException>(() => SmallModel(options).PropagateMask(frames, mask));

        // The number of frames per batch changes memory, not the result.
        var expected = SmallModel(FewSteps()).PropagateMask(frames, mask).ToArray();
        options = FewSteps();
        options.NumFrames = 3;
        using var model = SmallModel(options);
        Assert.Equal(expected, model.PropagateMask(frames, mask).ToArray());
        options.NumFrames = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => model.PropagateMask(frames, mask));
        Assert.Throws<ArgumentException>(() => SmallModel(FewSteps()).PropagateMask(frames, new Tensor<double>(new[] { 8, 8 })));
    }
}

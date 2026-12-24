namespace AiDotNet.ComputerVision.Detection.TextDetection;

/// <summary>The selection of the background pixels with the largest losses, which the text detectors train on.</summary>
internal static class HardNegativeSelection
{
    /// <summary>The k-th largest value (Hoare's selection), which reorders the array.</summary>
    public static double KthLargest(double[] values, int k)
    {
        int low = 0, high = values.Length - 1, target = k - 1;
        while (low < high)
        {
            double pivot = values[low + ((high - low) / 2)];
            int i = low, j = high;
            while (i <= j)
            {
                while (values[i] > pivot) i++;
                while (values[j] < pivot) j--;
                if (i > j) break;
                (values[i], values[j]) = (values[j], values[i]);
                i++;
                j--;
            }
            if (target <= j) high = j;
            else if (target >= i) low = i;
            else break;
        }
        return values[target];
    }
}

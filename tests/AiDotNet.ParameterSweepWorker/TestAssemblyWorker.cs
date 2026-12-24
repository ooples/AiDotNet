using System.Reflection;
using System.Runtime.Loader;

namespace AiDotNet.ParameterSweepWorker;

/// <summary>
/// Runs a method of the test assembly in this process, for tests that need a new process but the test assembly's own
/// set-up, such as its test licence.
/// </summary>
internal static class TestAssemblyWorker
{
    /// <param name="args">The test assembly's path, a type with a static <c>int Run(string[])</c>, and its arguments.</param>
    internal static int Run(string[] args)
    {
        string path = Path.GetFullPath(args[0]);
        string directory = Path.GetDirectoryName(path) ?? throw new ArgumentException($"'{path}' has no folder.");
        AssemblyLoadContext.Default.Resolving += (context, name) =>
        {
            string file = Path.Combine(directory, name.Name + ".dll");
            return File.Exists(file) ? context.LoadFromAssemblyPath(file) : null;
        };
        var type = AssemblyLoadContext.Default.LoadFromAssemblyPath(path).GetType(args[1], throwOnError: true);
        var run = type?.GetMethod("Run", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new MissingMethodException(args[1], "Run");
        return run.Invoke(null, [args[2..]]) is int exitCode ? exitCode : throw new InvalidOperationException("Run returned no exit code.");
    }
}

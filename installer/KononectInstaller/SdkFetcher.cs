using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;

namespace KononectInstaller;

/// <summary>
/// Brings the repository into a folder that need not be empty. `git clone` refuses one that holds anything, such as the programs the installer has
/// just put into `tools`, or what an installation that broke off has left behind.
/// </summary>
public static class SdkFetcher
{
    public const string Branch = "main";

    /// <summary>True if the folder is a checkout of another project, which must be left alone.</summary>
    public static bool BelongsToAnotherProject(string dir, string? origin) =>
        Directory.Exists(Path.Combine(dir, ".git")) && !string.IsNullOrWhiteSpace(origin) &&
        !origin.Trim().TrimEnd('/').Replace(".git", "").EndsWith("/kononect", StringComparison.OrdinalIgnoreCase);

    /// <summary>The git commands, in order. Files that are not part of the repository stay as they are.</summary>
    public static IEnumerable<string> Steps(string dir, string url)
    {
        var at = $"-C \"{dir}\" ";
        yield return $"init -q \"{dir}\"";
        yield return at + $"config remote.origin.url \"{url}\"";
        yield return at + "config remote.origin.fetch \"+refs/heads/*:refs/remotes/origin/*\"";
        yield return at + $"fetch --depth 1 origin {Branch}";
        yield return at + $"checkout -q -f -B {Branch} --track origin/{Branch}";
    }

    /// <summary>Exit code of the first step that fails, or 0. After a failure, no half repository is left that later updates would stumble over.</summary>
    public static async Task<int> FetchAsync(string dir, string url, Func<string, Task<int>> git)
    {
        var meta = new DirectoryInfo(Path.Combine(dir, ".git"));
        var ours = !meta.Exists;
        foreach (var step in Steps(dir, url))
        {
            var rc = await git(step);
            if (rc == 0) continue;
            meta.Refresh();
            if (ours && meta.Exists)
            {
                foreach (var f in meta.EnumerateFiles("*", SearchOption.AllDirectories)) f.Attributes = FileAttributes.Normal;
                meta.Delete(true);
            }
            return rc;
        }
        return 0;
    }
}

namespace AiDotNet.Configuration;

/// <summary>
/// Configuration for checkpointing during RL training.
/// </summary>
public class RLCheckpointConfig
{
    /// <summary>
    /// Directory to save checkpoints.
    /// </summary>
    public string CheckpointDirectory { get; set; } = "./checkpoints";

    /// <summary>
    /// Save checkpoint every N episodes.
    /// </summary>
    public int SaveEveryEpisodes { get; set; } = 100;

    /// <summary>
    /// Keep the best N checkpoints from this run, plus the newest for resuming. With evaluation enabled,
    /// only evaluated checkpoints compete for the best scores. Otherwise the recent training average determines rank.
    /// </summary>
    public int KeepBestN { get; set; } = 3;

    /// <summary>
    /// Save checkpoint on best reward improvement.
    /// </summary>
    public bool SaveOnBestReward { get; set; } = true;

    /// <summary>
    /// Whether training continues from the latest checkpoint in the directory, if there is one. The agent, the
    /// normalization statistics and the episode count are restored, and the remaining episodes are trained.
    /// Retention continues for checkpoints identified by this run. A version 1 checkpoint identifies only itself.
    /// </summary>
    public bool ResumeFromLatest { get; set; }
}

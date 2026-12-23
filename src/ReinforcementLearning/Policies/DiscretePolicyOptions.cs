using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Policies.Exploration;

namespace AiDotNet.ReinforcementLearning.Policies
{
    /// <summary>
    /// Configuration options for discrete action space policies in reinforcement learning.
    /// Discrete policies select from a finite set of actions using categorical (softmax) distributions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Discrete policies are fundamental to reinforcement learning in environments with finite action spaces,
    /// such as game playing (left/right/jump), robot arm control with discrete positions, or trading decisions
    /// (buy/sell/hold). The policy network outputs logits (unnormalized log probabilities) for each action,
    /// which are then converted to a probability distribution via softmax. Actions are sampled from this
    /// distribution during training to enable exploration, while the most probable action is typically
    /// selected during evaluation.
    /// </para>
    /// <para>
    /// This configuration class provides sensible defaults aligned with modern deep reinforcement learning
    /// best practices from libraries like Stable Baselines3 and RLlib.
    /// </para>
    /// <para><b>For Beginners:</b> Discrete policies are for situations where your AI agent must choose
    /// between specific, separate options rather than continuous values.
    ///
    /// Think of it like a video game character deciding between actions:
    /// - Move Left
    /// - Move Right
    /// - Jump
    /// - Duck
    ///
    /// The policy learns which action is best in each situation by:
    /// 1. Looking at the current state (what's on screen)
    /// 2. Calculating probabilities for each action (40% jump, 35% left, 20% right, 5% duck)
    /// 3. Choosing an action based on these probabilities
    ///
    /// During training, it draws its action with these probabilities, so it also tries less likely ones.
    /// During evaluation/playing, it picks the best action it has learned.
    ///
    /// This options class lets you configure:
    /// - How many different actions are available (ActionSize)
    /// - How complex the neural network should be (HiddenLayers)
    /// - How evenly it chooses (Temperature) and whether it explores further (ExplorationStrategy)
    /// </para>
    /// </remarks>
    /// <typeparam name="T">The numeric type used for calculations (float, double, etc.).</typeparam>
    public class DiscretePolicyOptions<T> : ModelOptions
    {
        /// <summary>
        /// Gets or sets the size of the observation/state space.
        /// </summary>
        /// <value>The number of input features that describe the environment state. Must be greater than 0.</value>
        /// <remarks>
        /// <para>
        /// The state size defines the dimensionality of observations from the environment. For example,
        /// in a CartPole environment this might be 4 (cart position, cart velocity, pole angle, pole velocity).
        /// In an Atari game using pixel inputs, this would be the flattened image size or number of features
        /// extracted from preprocessing.
        /// </para>
        /// <para><b>For Beginners:</b> This is how many numbers describe "what's happening" in your environment.
        ///
        /// Examples:
        /// - Simple game: 4 numbers (player X, player Y, enemy X, enemy Y)
        /// - Chess board: 64 squares × types of pieces = hundreds of features
        /// - Robot arm: 6 numbers (one for each joint angle)
        ///
        /// Set this to match your environment's observation space size.
        /// </para>
        /// </remarks>
        public int StateSize { get; set; } = 0;

        /// <summary>
        /// Gets or sets the number of discrete actions available to the agent.
        /// </summary>
        /// <value>The number of distinct actions the agent can choose from. Must be greater than 0.</value>
        /// <remarks>
        /// <para>
        /// This defines the output size of the policy network and the dimensionality of the action probability
        /// distribution. Common values range from 2 (binary decisions) to hundreds (complex action spaces like
        /// language models). The network outputs logits for each action, which are converted to probabilities
        /// via softmax.
        /// </para>
        /// <para><b>For Beginners:</b> How many different actions can your agent choose from?
        ///
        /// Examples:
        /// - Trading bot: 3 actions (buy, sell, hold)
        /// - Pac-Man: 4 actions (up, down, left, right)
        /// - Fighting game: 12 actions (punch, kick, block, move in 4 directions, etc.)
        ///
        /// More actions make learning harder because the agent has more to explore.
        /// Start simple with fewer actions when possible.
        /// </para>
        /// </remarks>
        public int ActionSize { get; set; } = 0;

        /// <summary>
        /// Gets or sets the architecture of hidden layers in the policy network.
        /// </summary>
        /// <value>An array where each element specifies the number of neurons in that hidden layer.
        /// Defaults to [128, 128] for a two-layer network with 128 neurons each.</value>
        /// <remarks>
        /// <para>
        /// The hidden layer configuration determines the network's capacity to learn complex policies.
        /// Deeper networks (more layers) can learn more complex relationships but are harder to train
        /// and slower to execute. Wider networks (more neurons per layer) increase capacity without
        /// adding depth. The default [128, 128] works well for many problems including Atari games
        /// and robotic control tasks. For simple problems (like CartPole), [64] may suffice. For
        /// complex problems (like Go or high-dimensional robotics), consider [256, 256, 256] or larger.
        /// </para>
        /// <para><b>For Beginners:</b> This controls how "smart" your neural network can be.
        ///
        /// The default [128, 128] means:
        /// - Your network has 2 hidden layers
        /// - Each layer has 128 artificial neurons
        /// - This creates a network like: Input → [128 neurons] → [128 neurons] → Output
        ///
        /// Think of layers like levels of thinking:
        /// - First layer: Recognizes basic patterns ("is enemy close?")
        /// - Second layer: Combines patterns into strategies ("enemy close + have weapon = attack")
        ///
        /// You might want more layers/neurons [256, 256, 256] if:
        /// - Your problem is very complex (chess, robot navigation)
        /// - Simple networks aren't learning well
        /// - You have lots of training data and computing power
        ///
        /// You might want fewer [64] or [64, 64] if:
        /// - Your problem is simple (tic-tac-toe, balancing a pole)
        /// - Training is too slow
        /// - You're just experimenting
        ///
        /// Good rule of thumb: Start with the default and adjust based on results.
        /// </para>
        /// </remarks>
        public int[] HiddenLayers { get; set; } = new int[] { 128, 128 };

        /// <summary>Gets or sets the loss <c>Train</c> uses to imitate an action.</summary>
        /// <value>Defaults to null: the negative log-likelihood of the action, which fits the whole distribution. A loss
        /// function is put on the action probabilities instead.</value>
        public ILossFunction<T>? LossFunction { get; set; }

        /// <summary>
        /// Gets or sets the exploration applied to the sampled action during training. None by default: the policy samples
        /// its actions, so it explores by itself, and another strategy on top changes the odds the training relies on.
        /// </summary>
        public IExplorationStrategy<T> ExplorationStrategy { get; set; } = new NoExploration<T>();

        /// <summary>
        /// The number the action preferences are divided by before the soft-max. Above 1 the choice is more even, below 1
        /// it favours the best action more strongly. The soft-max of Sutton and Barto has none, which is 1.
        /// </summary>
        [AiDotNet.Attributes.PaperDefault(1.0, Source = "Sutton and Barto 2018, Eq. 13.2: the soft-max of the action preferences themselves")]
        public double Temperature { get; set; } = 1.0;
    }
}

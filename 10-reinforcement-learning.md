# Reinforcement Learning: Learning from Actions and Rewards

## Chapter Goals

By the end, you should be able to describe the agent-environment loop, explain rewards and policies, distinguish reinforcement learning from supervised learning, and recognize when experimentation is unsafe or unnecessarily complex.

Companion code: [Q-learning example](examples/03_q_learning.py).

## 1. The Practical Problem

A robot in a simulated warehouse must move packages to a destination. At each moment it can choose an action such as moving left, moving forward, or picking up a package. It does not receive a correct action label for every possible situation. Instead, it receives feedback such as a reward for reaching the goal or a penalty for a collision.

This differs from a labeled-image task. In supervised learning, each training example comes with the desired answer. In reinforcement learning, an agent acts and receives feedback from the consequences of its actions.

## 2. The Agent-Environment Loop

A reinforcement-learning system is often described using these terms:

- **Agent:** the learner or decision-maker.
- **Environment:** the world the agent interacts with.
- **State:** information describing the current situation available to the agent.
- **Action:** a choice the agent can make.
- **Reward:** a numerical feedback signal after an action or outcome.
- **Policy:** the agent's strategy for choosing actions from states.
- **Episode:** one interaction sequence, such as a game from start to finish.

The loop is: observe a state, choose an action, receive a reward and a new state, and continue. The objective is usually to learn a policy that collects high total reward over time. A reward may arrive later than the action that caused it, which makes the learning problem harder.

### A Technical View: Markov Decision Processes

Many introductory problems are described as a **Markov decision process (MDP)**. It specifies states, actions, rewards, and how the environment changes after an action. The Markov assumption means the current state contains the information needed to predict the next state and reward; if it omits important history, the model may need additional state or memory.

The discounted return from time $t$ is often written as:

$$
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots
$$

Here $r_t$ is the reward at time $t$ and $\gamma$ is a discount factor between 0 and 1. A smaller $\gamma$ emphasizes nearer rewards; a larger one values longer-term rewards more. The objective is to find a policy with high expected return, not merely a high immediate reward.

## 3. Worked Example: A Grid Navigation Task

A simulated agent starts in a grid and must reach a goal without entering blocked cells.

- State: the agent's current grid location.
- Actions: move up, down, left, or right.
- Reward: a positive value for reaching the goal and a small negative value for each step or collision.
- Policy: the rule the agent learns for selecting a move from its current location.

A route that gets a small immediate reward may lead to a larger future reward. The agent therefore needs to evaluate sequences of actions, not just choose the action with the largest immediate payoff.

## 4. Exploration and Exploitation

The agent faces a trade-off:

- **Exploration:** try actions to learn what they lead to.
- **Exploitation:** choose actions already believed to work well.

Only exploiting may miss a better strategy. Exploring too much may waste time or create risk. In simulation, experimentation can be repeated cheaply. In real systems such as robots or industrial processes, unsafe exploration may cause damage, so constraints and safe test environments matter.

## 5. Rewards Shape Behavior

A reward is a designed measurement of what the system should achieve. If the reward captures the goal poorly, the agent can optimize the number while behaving in an undesirable way. This is sometimes called **reward hacking**: exploiting a gap between the specified reward and the intended outcome.

For example, if a warehouse robot is rewarded only for speed, it may learn a route that is fast but unsafe. A more complete design must account for safety and task success, and the resulting behavior must be evaluated beyond the reward number.

## 6. Broad Method Families

The choice depends partly on the action and state space:

- **Tabular Q-learning:** stores an estimated value $Q(s,a)$ for each state-action pair. It is useful for a small, discrete state space such as a simple grid world, but the table becomes impractical when states are numerous or continuous. A basic update is:

   $$
   Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
   $$

   Here $s$ is the current state, $a$ the selected action, $r$ the received reward, $s'$ the next state, $\alpha$ the learning rate, and $\gamma$ the discount factor. The bracketed term measures the difference between the current estimate and a one-step improved target.
- **Deep Q-Network (DQN):** uses a neural network to approximate action values instead of a table. It can handle large observations such as game images when the action set is discrete. It is more complex and can be unstable; it is not the default for continuous actions.
- **Policy-gradient and actor-critic methods:** learn a policy directly, sometimes alongside a value estimate that helps judge outcomes. Methods such as PPO are used for discrete or continuous control tasks, including simulated robotics. They require careful tuning and can consume many environment interactions.
- **Model-based planning:** uses a known or learned model of how actions change the environment, then plans with that model. It can reduce trial-and-error interactions, but an inaccurate learned model can lead to poor plans.

These are model families, not a universal ranking. Start with a small tabular method for a tiny discrete simulator; consider value approximation for large discrete observations; consider policy-based methods for continuous controls. Compare with planning or a supervised imitation baseline when appropriate. All rely on a useful environment, reward design, and evaluation.

## 7. Where It Fits

Reinforcement learning may be useful when:

- Decisions happen in sequences, where today's action affects later situations.
- The system can interact with an environment or a faithful simulator.
- Outcomes can be expressed as a useful reward signal.
- There is a way to explore safely and evaluate policies before real deployment.

Examples include game-playing, simulated robotics, some resource-allocation problems, and control systems. These are not automatic recommendations: a supervised model, a planner, or a set of explicit rules may solve the problem more simply and safely.

It is usually a poor first choice when a static dataset already contains reliable input-action examples and the task is simply to imitate them, when reward is difficult to define, or when trial and error is unsafe and no suitable simulator exists.

## 8. How It Differs from Supervised Learning

| Supervised learning | Reinforcement learning |
| --- | --- |
| Training examples include desired targets. | The agent chooses actions and receives rewards. |
| Each example can often be scored independently. | Outcomes may depend on a sequence of actions. |
| Feedback usually says what the target answer is. | Feedback may only say how good an outcome was, sometimes later. |
| Common tasks: classify an image or estimate a price. | Common tasks: learn a policy for navigation or control. |

A reward is not simply a label. A reward grades an outcome or action; it may not identify the one correct action for every state.

## 9. Evaluation and Safety

Evaluate learned policies in a simulator or controlled setting before considering real use. Measure success, failures, safety violations, and variability across repeated runs. A high average reward can hide rare but severe failures. Simulators may also differ from the real environment, so transfer from simulation requires careful validation and safeguards.

For high-consequence systems, do not treat autonomous trial and error as an acceptable default. Use safe constraints, human oversight, domain review, and explicit stopping conditions appropriate to the application.

## 10. Common Mistakes and Limitations

- **Poorly designed rewards:** the agent optimizes the proxy, not the intended goal.
- **Unsafe exploration:** learning by trial and error can be costly or harmful outside a simulator.
- **Delayed feedback:** it can be difficult to know which earlier action contributed to an outcome.
- **Sample inefficiency:** an agent may need many interactions to learn well.
- **Overfitting to a simulator:** a policy that succeeds in simulation may fail in a different real environment.
- **Ignoring rare failures:** average reward may hide dangerous edge cases.
- **Using RL for a static prediction problem:** if labeled examples already answer the task, supervised learning may be simpler.

## 11. Review

**Takeaway:** Reinforcement learning learns a policy through action and reward sequences; it is most appropriate when decisions affect future outcomes and exploration can be performed safely.

1. **Question:** What is the difference between a reward and a supervised target?
   **Answer:** A target is the desired answer for an example; a reward evaluates an action or outcome and may not say which exact action was correct.
2. **Question:** What is a policy?
   **Answer:** A strategy mapping observed states to actions.
3. **Question:** Why can maximizing reward produce undesirable behavior?
   **Answer:** The reward may be an incomplete proxy for the real goal, allowing the agent to exploit the mismatch.
4. **Question:** Why test in simulation before real-world exploration?
   **Answer:** It can reduce risk and cost, though simulator success still must be validated against real conditions.

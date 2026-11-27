"""A tiny tabular Q-learning agent in a one-dimensional grid world."""

import random


random.seed(3)
state_count = 5
goal_state = state_count - 1
# Each state has two actions: move left (-1) or right (+1).
actions = (-1, 1)
q_values = [[0.0, 0.0] for _ in range(state_count)]
learning_rate = 0.2
discount = 0.95
exploration_rate = 1.0

for episode in range(800):
    state = 0

    for _ in range(20):
        if random.random() < exploration_rate:
            action_index = random.randrange(len(actions))
        else:
            action_index = 0 if q_values[state][0] >= q_values[state][1] else 1

        next_state = max(0, min(goal_state, state + actions[action_index]))
        reached_goal = next_state == goal_state
        reward = 1.0 if reached_goal else -0.02
        best_future_value = 0.0 if reached_goal else max(q_values[next_state])
        target = reward + discount * best_future_value

        # Q(s,a) moves toward reward + discounted best future value.
        old_value = q_values[state][action_index]
        q_values[state][action_index] = old_value + learning_rate * (target - old_value)
        state = next_state

        if reached_goal:
            break

    exploration_rate = max(0.05, exploration_rate * 0.99)

# Follow the learned policy without exploration to inspect its route.
state = 0
route = [state]
for _ in range(10):
    action_index = 0 if q_values[state][0] >= q_values[state][1] else 1
    state = max(0, min(goal_state, state + actions[action_index]))
    route.append(state)
    if state == goal_state:
        break

print("Learned route:", route)
print("Q-values by state (left, right):")
for state, values in enumerate(q_values):
    print(f"{state}: {values}")

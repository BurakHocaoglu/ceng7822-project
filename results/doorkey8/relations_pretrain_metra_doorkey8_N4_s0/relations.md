# Skill relations on doorkey8 (60 eval layouts)

## Can-follow: P(B succeeds | A first) - P(B succeeds alone)

| A \ B | metra:z0 | metra:z1 | metra:z2 | metra:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| metra:z0 | -0.07 | +0.00 | +0.00 | +0.00 | +0.00 | +0.07 | +0.00 |
| metra:z1 | -0.02 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| metra:z2 | -0.05 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| metra:z3 | -0.08 | +0.00 | +0.00 | +0.00 | +0.00 | +0.03 | +0.00 |
| script:get_key | -0.12 | +0.00 | +0.00 | +0.00 | +0.00 | +1.00 | +0.00 |
| script:open_door | -0.10 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| script:go_goal | -0.10 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| alone | 0.12 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |

## P(B gains 'key' | A first)

| A \ B | metra:z0 | metra:z1 | metra:z2 | metra:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| metra:z0 | 0.05 | 0.00 | 0.02 | 0.00 | 0.90 | 0.00 | 0.00 |
| metra:z1 | 0.08 | 0.00 | 0.00 | 0.10 | 1.00 | 0.00 | 0.00 |
| metra:z2 | 0.07 | 0.00 | 0.00 | 0.08 | 1.00 | 0.00 | 0.00 |
| metra:z3 | 0.03 | 0.00 | 0.00 | 0.02 | 0.92 | 0.00 | 0.00 |
| script:get_key | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:open_door | 0.02 | 0.00 | 0.00 | 0.05 | 1.00 | 0.00 | 0.00 |
| script:go_goal | 0.02 | 0.03 | 0.00 | 0.02 | 1.00 | 0.00 | 0.00 |
| alone | 0.10 | 0.00 | 0.00 | 0.05 | 1.00 | 0.00 | 0.00 |

## P(B gains 'door' | A first)

| A \ B | metra:z0 | metra:z1 | metra:z2 | metra:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| metra:z0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.07 | 0.00 |
| metra:z1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| metra:z2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| metra:z3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 |
| script:get_key | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| script:open_door | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:go_goal | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| alone | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Must-come-before verdicts (effect level)

- **script:open_door**: 'key' must come before 'door' (P = 0.92 with, 0.00 without; n = 933, 2487)
- **script:go_goal**: 'door' must come before 'goal' (P = 1.00 with, 0.00 without; n = 76, 3344)

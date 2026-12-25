# Skill relations on doorkey8 (60 eval layouts)

## Can-follow: P(B succeeds | A first) - P(B succeeds alone)

| A \ B | random:z0 | random:z1 | random:z2 | random:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random:z0 | - | - | - | - | +0.00 | +0.05 | +0.00 |
| random:z1 | - | - | - | - | +0.00 | +0.17 | +0.00 |
| random:z2 | - | - | - | - | +0.00 | +0.22 | +0.02 |
| random:z3 | - | - | - | - | +0.00 | +0.02 | +0.00 |
| script:get_key | - | - | - | - | +0.00 | +1.00 | +0.00 |
| script:open_door | - | - | - | - | +0.00 | +0.00 | +0.00 |
| script:go_goal | - | - | - | - | +0.00 | +0.00 | +0.00 |
| alone | - | - | - | - | 1.00 | 0.00 | 0.00 |

## P(B gains 'key' | A first)

| A \ B | random:z0 | random:z1 | random:z2 | random:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random:z0 | 0.07 | 0.13 | 0.12 | 0.02 | 0.92 | 0.00 | 0.00 |
| random:z1 | 0.05 | 0.03 | 0.05 | 0.05 | 0.85 | 0.00 | 0.00 |
| random:z2 | 0.03 | 0.07 | 0.07 | 0.02 | 0.78 | 0.00 | 0.00 |
| random:z3 | 0.07 | 0.17 | 0.15 | 0.02 | 0.95 | 0.00 | 0.00 |
| script:get_key | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:open_door | 0.07 | 0.07 | 0.07 | 0.02 | 1.00 | 0.00 | 0.00 |
| script:go_goal | 0.08 | 0.23 | 0.05 | 0.02 | 1.00 | 0.00 | 0.00 |
| alone | 0.10 | 0.20 | 0.20 | 0.05 | 1.00 | 0.00 | 0.00 |

## P(B gains 'door' | A first)

| A \ B | random:z0 | random:z1 | random:z2 | random:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random:z0 | 0.00 | 0.02 | 0.02 | 0.00 | 0.00 | 0.05 | 0.00 |
| random:z1 | 0.00 | 0.02 | 0.02 | 0.00 | 0.00 | 0.15 | 0.00 |
| random:z2 | 0.00 | 0.02 | 0.00 | 0.02 | 0.00 | 0.22 | 0.00 |
| random:z3 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |
| script:get_key | 0.02 | 0.00 | 0.02 | 0.00 | 0.00 | 1.00 | 0.00 |
| script:open_door | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:go_goal | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| alone | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## P(B gains 'goal' | A first)

| A \ B | random:z0 | random:z1 | random:z2 | random:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random:z0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| random:z1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| random:z2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 |
| random:z3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:get_key | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:open_door | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:go_goal | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| alone | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Must-come-before verdicts (effect level)

- **script:open_door**: 'key' must come before 'door' (P = 0.91 with, 0.00 without; n = 1157, 2262)
- **script:go_goal**: 'door' must come before 'goal' (P = 0.99 with, 0.00 without; n = 95, 3324)

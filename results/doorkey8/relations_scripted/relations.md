# Skill relations on doorkey8 (60 eval layouts)

## Can-follow: P(B succeeds | A first) - P(B succeeds alone)

| A \ B | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- |
| script:get_key | +0.00 | +1.00 | +0.00 |
| script:open_door | +0.00 | +0.00 | +0.00 |
| script:go_goal | +0.00 | +0.00 | +0.00 |
| alone | 1.00 | 0.00 | 0.00 |

## P(B gains 'key' | A first)

| A \ B | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- |
| script:get_key | 0.00 | 0.00 | 0.00 |
| script:open_door | 1.00 | 0.00 | 0.00 |
| script:go_goal | 1.00 | 0.00 | 0.00 |
| alone | 1.00 | 0.00 | 0.00 |

## P(B gains 'door' | A first)

| A \ B | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- |
| script:get_key | 0.00 | 1.00 | 0.00 |
| script:open_door | 0.00 | 0.00 | 0.00 |
| script:go_goal | 0.00 | 0.00 | 0.00 |
| alone | 0.00 | 0.00 | 0.00 |

## Must-come-before verdicts (effect level)

- **script:open_door**: 'key' must come before 'door' (P = 0.83 with, 0.00 without; n = 360, 420)
- **script:go_goal**: 'door' must come before 'goal' (P = 1.00 with, 0.00 without; n = 60, 720)

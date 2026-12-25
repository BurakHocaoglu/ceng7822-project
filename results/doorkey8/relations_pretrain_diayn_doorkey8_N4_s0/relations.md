# Skill relations on doorkey8 (60 eval layouts)

## Can-follow: P(B succeeds | A first) - P(B succeeds alone)

| A \ B | diayn:z0 | diayn:z1 | diayn:z2 | diayn:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| diayn:z0 | +0.02 | -0.02 | -0.02 | +0.00 | +0.00 | +0.62 | +0.00 |
| diayn:z1 | +0.00 | +0.00 | -0.02 | -0.02 | +0.00 | +0.48 | +0.00 |
| diayn:z2 | +0.00 | -0.05 | -0.02 | -0.02 | +0.00 | +0.37 | +0.00 |
| diayn:z3 | +0.02 | -0.07 | -0.02 | +0.02 | +0.00 | +0.58 | +0.05 |
| script:get_key | -0.02 | -0.10 | -0.02 | -0.02 | +0.00 | +1.00 | +0.00 |
| script:open_door | +0.02 | +0.02 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| script:go_goal | +0.02 | +0.03 | -0.02 | +0.00 | +0.00 | +0.00 | +0.00 |
| alone | 0.02 | 0.10 | 0.02 | 0.03 | 1.00 | 0.00 | 0.00 |

## P(B gains 'key' | A first)

| A \ B | diayn:z0 | diayn:z1 | diayn:z2 | diayn:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| diayn:z0 | 0.35 | 0.15 | 0.20 | 0.25 | 0.48 | 0.00 | 0.00 |
| diayn:z1 | 0.20 | 0.17 | 0.28 | 0.27 | 0.55 | 0.00 | 0.00 |
| diayn:z2 | 0.12 | 0.17 | 0.15 | 0.28 | 0.50 | 0.00 | 0.00 |
| diayn:z3 | 0.22 | 0.13 | 0.23 | 0.18 | 0.48 | 0.00 | 0.00 |
| script:get_key | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:open_door | 0.52 | 0.33 | 0.53 | 0.50 | 1.00 | 0.00 | 0.00 |
| script:go_goal | 0.37 | 0.45 | 0.53 | 0.50 | 1.00 | 0.00 | 0.00 |
| alone | 0.52 | 0.48 | 0.53 | 0.52 | 1.00 | 0.00 | 0.00 |

## P(B gains 'door' | A first)

| A \ B | diayn:z0 | diayn:z1 | diayn:z2 | diayn:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| diayn:z0 | 0.07 | 0.00 | 0.08 | 0.02 | 0.00 | 0.55 | 0.00 |
| diayn:z1 | 0.05 | 0.05 | 0.05 | 0.05 | 0.00 | 0.48 | 0.00 |
| diayn:z2 | 0.05 | 0.05 | 0.02 | 0.07 | 0.00 | 0.35 | 0.00 |
| diayn:z3 | 0.05 | 0.03 | 0.02 | 0.07 | 0.00 | 0.55 | 0.00 |
| script:get_key | 0.13 | 0.08 | 0.07 | 0.17 | 0.00 | 1.00 | 0.00 |
| script:open_door | 0.02 | 0.03 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 |
| script:go_goal | 0.00 | 0.02 | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 |
| alone | 0.00 | 0.05 | 0.07 | 0.05 | 0.00 | 0.00 | 0.00 |

## P(B gains 'goal' | A first)

| A \ B | diayn:z0 | diayn:z1 | diayn:z2 | diayn:z3 | script:get_key | script:open_door | script:go_goal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| diayn:z0 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| diayn:z1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| diayn:z2 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| diayn:z3 | 0.02 | 0.02 | 0.00 | 0.02 | 0.00 | 0.00 | 0.05 |
| script:get_key | 0.02 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 |
| script:open_door | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| script:go_goal | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| alone | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Must-come-before verdicts (effect level)

- **script:open_door**: 'key' must come before 'door' (P = 0.85 with, 0.00 without; n = 2075, 1279)
- **script:go_goal**: 'door' must come before 'goal' (P = 0.96 with, 0.00 without; n = 304, 3037)

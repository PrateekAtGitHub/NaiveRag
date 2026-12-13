# Deployment Process

Deployments to production happen through the ArgoCD pipeline after a pull request is merged to `main`.
Every change requires one approving code review and passing CI (unit tests, integration tests, SAST scan).

Production deploys are frozen on Fridays after 14:00 UTC and during the end-of-year freeze from 20 December to 3 January.
Emergency fixes during a freeze need approval from the Director of Engineering.

Rollbacks are done with `argocd app rollback <app> <revision>`; the target rollback time is under 5 minutes.

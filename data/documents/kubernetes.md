# Kubernetes memory limits

A container that exceeds its memory limit can be terminated by the kernel's out-of-memory mechanism. Kubernetes may report OOMKilled. A restart depends on the workload's restart policy. Inspect pod status and events, review application memory usage, and configure appropriate requests and limits.

A Service provides a stable network endpoint for selected pods. A Deployment manages replica sets and rolling updates.

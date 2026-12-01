Place the API worker and HTTP load balancer here.
Keep worker lifecycle, request routing, streaming, health checks, and failure
handling explicit. The launch script starts workers only; it does not implement
the load balancer.

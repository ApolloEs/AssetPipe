# The gpu-tunnel compose service (profile "gpu"): an SSH client and nothing else.
FROM alpine:3.20
RUN apk add --no-cache openssh-client jq
COPY gpu/tunnel.sh /tunnel.sh
ENTRYPOINT ["sh", "/tunnel.sh"]

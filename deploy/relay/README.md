# Running an AgentRuntime relay

AgentRuntime's peer relay (`python -m agentruntime.peers`, [PEERS.md §8](../../PEERS.md#8-relay-and-mailbox)) lets
devices on different networks pair and talk, and keeps end-to-end encrypted mail for a device that
is off. These files are an example for running one on Kubernetes, behind an HTTPS ingress that
already has a public certificate. Nothing here is applied by CI. Adapt names, sizes and the
ingress to your cluster.

| File | What it is |
| --- | --- |
| `Dockerfile` | `kallam-agentruntime[peers]` from this repository (includes `websockets`), user 10001, `python -m agentruntime.peers`; by default `--ws-port 8080` |
| `k8s/relay.yaml` | `PersistentVolumeClaim`, `Deployment` (1 replica), `Service` (`ClusterIP`), `Ingress` |

## How it is exposed

The relay listens for WebSocket on `--ws-port` (PEERS.md §8.4) and the ingress carries it on 443:
devices use `wss://relay.example.com/peer-relay`, the ingress's certificate checked against the
system's trust store, no pin. The ingress ends the devices' TLS, so whoever runs it sees what the
relay sees (frames, ids, tokens); links still carry the devices' own TLS end to end and mail is
ratchet-encrypted.

- **Ingress.** Route one path (`--ws-path`) to the Service, upgrades allowed. Register streams and
  links last hours: the ingress's read and send timeouts must be well above the relay's 30 s pings
  (the example sets ingress-nginx's `proxy-read-timeout` / `proxy-send-timeout` to 3600). Other
  controllers have their own settings for WebSocket and idle timeouts.
- **Client addresses.** The relay's per-IP limits (PEERS.md §8.3) need clients' addresses. Give
  `--trust-forwarded` the ingress controller's pod CIDR, and nothing wider: the relay then takes
  the client from `X-Forwarded-For` (rightmost untrusted hop) only on connections from there.
- **Health.** `--ws-health /healthz` answers a plain `GET` with `200 ok`; the probes use it. A TCP
  probe works too, but every one is a failed opening handshake (logged at DEBUG).
- **Who may use it.** `--token-file`: a device must give an access token listed in the file (AgentRuntime's
  `relay_token`, sent on `register`, `connect` and `accept`, and again every 15 minutes). The file
  is read again when it changes, so a token rotates without a restart. Posts to a mailbox need a
  delivery token the recipient handed out at pairing, not an access token. A host that embeds the
  relay can check its own session tokens instead (`Relay(authorize=…)`, PEERS.md §8.3).
- **Mailbox.** SQLite under `--data` on the volume, keyed by a 32-byte secret from a Secret kept
  apart from the volume. All mail is capped at `--max-total-mb`. One replica, `Recreate`: one
  process owns the database.
- **Hardening.** Non-root (10001), read-only root filesystem (`/tmp` is an `emptyDir`), no
  capabilities, no service-account token, `RuntimeDefault` seccomp. The relay makes no outbound
  connections, so a NetworkPolicy may deny all egress.

## 1. Build and push the image

From the repository root:

```sh
docker build -f deploy/relay/Dockerfile -t registry.example.com/agentruntime-relay:TAG .
docker push registry.example.com/agentruntime-relay:TAG
```

## 2. Create the secrets

```sh
kubectl -n NAMESPACE create secret generic kare-relay-mailbox \
  --from-file=secret=<(head -c 32 /dev/urandom)
TOKEN=$(openssl rand -base64 32 | tr '+/' '-_' | tr -d '=')
kubectl -n NAMESPACE create secret generic kare-relay-access --from-literal=tokens="$TOKEN"
echo "$TOKEN"   # every device that uses the relay needs it
```

Keep `kare-relay-mailbox` as long as the volume: without the same secret the kept mail can't be
read.

## 3. Apply

In `k8s/relay.yaml`, set the image, the host and its TLS secret on the Ingress, the
`--trust-forwarded` CIDR, and the PVC's storage class if the default one won't do. Then:

```sh
kubectl -n NAMESPACE apply -f deploy/relay/k8s/relay.yaml
kubectl -n NAMESPACE rollout status deployment/kare-relay
curl -sS https://relay.example.com/peer-relay   # 426 Upgrade Required: the path reaches the relay
```

The address devices use is `wss://relay.example.com/peer-relay`. In Floors: **RELAY** in the
header, the address and the token, **Try and keep**. Every device must use the same address.

## 4. Rotate

- **Token:** add the new one as a second line, move every device to it, then remove the old one.
  The relay reads the file again when the Secret's mounted copy changes (within a minute or two).

  ```sh
  kubectl -n NAMESPACE create secret generic kare-relay-access \
    --from-literal=tokens="$(printf '%s\n%s\n' "$OLD" "$NEW")" --dry-run=client -o yaml | kubectl apply -f -
  ```

- **Mailbox secret:** changing it makes the kept mail unreadable; do it only with an empty
  mailbox, and restart the pod.

## Alternative: raw TLS on its own port

Without an HTTP ingress, the relay can speak TLS itself on `--port` (7300 by default) behind a
`LoadBalancer` Service. Give it `--tls-cert` and `--tls-key` (a mounted `kubernetes.io/tls`
Secret; it reloads renewed files within a minute). With a certificate from a public CA, devices
use `tls://relay.example.com:7300`; with a self-signed one, `tls://host:7300#spki=<pin>`, the pin
logged when the relay loads the certificate (PEERS.md §8.3), and stable while the key is. In
the Deployment, replace `--ws-*` and `--trust-forwarded` with `--port=7300`, `--tls-cert` and
`--tls-key`, use `tcpSocket` probes on 7300, and expose it with:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: kare-relay
spec:
  type: LoadBalancer
  # Keeps clients' addresses, which the per-IP limits need.
  externalTrafficPolicy: Local
  selector:
    app: kare-relay
  ports:
    - name: relay
      port: 7300
      targetPort: 7300
      protocol: TCP
```

Both listeners can run in one process (`--port` and `--ws-port` together), sharing one mailbox.

## Logs

The relay logs its listening addresses and each certificate load with the pin (INFO), and
failures (WARNING). It never sees what devices say.

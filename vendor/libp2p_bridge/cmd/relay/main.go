package main

import (
	"crypto/rand"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
	libp2pquic "github.com/libp2p/go-libp2p/p2p/transport/quic"
	"github.com/libp2p/go-libp2p/p2p/transport/tcp"
)

func loadOrCreateIdentity(path string) (crypto.PrivKey, error) {
	raw, err := os.ReadFile(path)
	if err == nil {
		return crypto.UnmarshalPrivateKey(raw)
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	priv, _, err := crypto.GenerateEd25519Key(rand.Reader)
	if err != nil {
		return nil, err
	}
	enc, err := crypto.MarshalPrivateKey(priv)
	if err != nil {
		return nil, err
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, err
		}
	}
	if err := os.WriteFile(path, enc, 0o600); err != nil {
		return nil, err
	}
	return priv, nil
}

func main() {
	port := flag.Int("port", 4001, "UDP/TCP listen port for Circuit Relay v2")
	publicIP := flag.String("public-ip", "", "Optional public IPv4/IPv6 to print ready-to-paste relay multiaddr")
	maxReservations := flag.Int("max-reservations", 128, "Max concurrent peer reservations")
	keyPath := flag.String("key", "", "Optional path to persist Ed25519 identity key (keeps Peer ID constant across restarts)")
	flag.Parse()

	listenAddrs := []string{
		fmt.Sprintf("/ip4/0.0.0.0/udp/%d/quic-v1", *port),
		fmt.Sprintf("/ip4/0.0.0.0/tcp/%d", *port),
		fmt.Sprintf("/ip6/::/udp/%d/quic-v1", *port),
		fmt.Sprintf("/ip6/::/tcp/%d", *port),
	}

	opts := []libp2p.Option{
		libp2p.ListenAddrStrings(listenAddrs...),
		libp2p.Transport(libp2pquic.NewTransport),
		libp2p.Transport(tcp.NewTCPTransport),
		libp2p.ForceReachabilityPublic(),
		libp2p.EnableNATService(),
	}
	if *keyPath != "" {
		priv, err := loadOrCreateIdentity(*keyPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[-] Failed to load/create relay identity key %s: %v\n", *keyPath, err)
			os.Exit(1)
		}
		opts = append(opts, libp2p.Identity(priv))
		fmt.Printf("[Relay] Using persistent identity key: %s\n", *keyPath)
	}

	h, err := libp2p.New(opts...)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[-] Failed to start libp2p relay host: %v\n", err)
		os.Exit(1)
	}
	defer h.Close()

	// Generous Circuit Relay v2 limits so DCUtR hole-punching AND full fallback relaying work cleanly
	rc := relay.DefaultResources()
	rc.MaxReservations = *maxReservations
	rc.MaxCircuits = 64
	rc.BufferSize = 64 * 1024
	rc.MaxReservationsPerPeer = 8
	rc.MaxReservationsPerIP = 32
	rc.Limit = &relay.RelayLimit{
		Duration: 24 * time.Hour,
		Data:     10 * 1024 * 1024 * 1024, // 10 GiB per relayed circuit
	}

	if _, err := relay.New(h, relay.WithResources(rc)); err != nil {
		fmt.Fprintf(os.Stderr, "[-] Failed to enable Circuit Relay v2: %v\n", err)
		os.Exit(1)
	}

	fmt.Println("=================================================================")
	fmt.Println("      OPENGP LIBP2P CIRCUIT RELAY v2 SERVER (QUIC + TCP)        ")
	fmt.Println("=================================================================")
	fmt.Printf("Peer ID : %s\n", h.ID().String())
	fmt.Println("Listen Multiaddrs:")
	for _, a := range h.Addrs() {
		fmt.Printf("  %s/p2p/%s\n", a.String(), h.ID().String())
	}
	if *publicIP != "" {
		fmt.Println("\nCopy into config.json -> communicator.libp2p.relay_addrs:")
		fmt.Printf("  \"/ip4/%s/udp/%d/quic-v1/p2p/%s\"\n", *publicIP, *port, h.ID().String())
		fmt.Printf("  \"/ip4/%s/tcp/%d/p2p/%s\"\n", *publicIP, *port, h.ID().String())
	}
	fmt.Println("=================================================================")

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	<-sigCh
	fmt.Println("\n[Relay] Shutting down.")
}

package main

/*
#include <stdint.h>
#include <stdlib.h>
*/
import "C"

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/client"
	"github.com/libp2p/go-libp2p/p2p/protocol/holepunch"
	"github.com/libp2p/go-libp2p/p2p/protocol/ping"
	libp2pquic "github.com/libp2p/go-libp2p/p2p/transport/quic"
	"github.com/libp2p/go-libp2p/p2p/transport/tcp"
	ma "github.com/multiformats/go-multiaddr"
)

const actProtocol = protocol.ID("/opengp/act/1.0.0")
const maxFrameBytes = 512 * 1024 * 1024 // 512 MiB safety cap

type dcutrTracer struct{}

func (d *dcutrTracer) Trace(evt *holepunch.Event) {
	if evt == nil {
		return
	}
	switch e := evt.Evt.(type) {
	case *holepunch.StartHolePunchEvt:
		fmt.Printf("[libp2p][DCUtR] Start punch to %s (rtt=%v, remote_addrs=%v)\n", evt.Remote, e.RTT, e.RemoteAddrs)
	case *holepunch.HolePunchAttemptEvt:
		fmt.Printf("[libp2p][DCUtR] Punch attempt #%d to %s\n", e.Attempt, evt.Remote)
	case *holepunch.EndHolePunchEvt:
		fmt.Printf("[libp2p][DCUtR] End punch to %s (success=%v, elapsed=%v, err=%q)\n", evt.Remote, e.Success, e.EllapsedTime, e.Error)
	case *holepunch.DirectDialEvt:
		fmt.Printf("[libp2p][DCUtR] Direct dial to %s (success=%v, elapsed=%v, err=%q)\n", evt.Remote, e.Success, e.EllapsedTime, e.Error)
	case *holepunch.ProtocolErrorEvt:
		fmt.Printf("[libp2p][DCUtR] Protocol error with %s: %s\n", evt.Remote, e.Error)
	}
}

type peerMonitor struct {
	cancel context.CancelFunc
}

type nodeInstance struct {
	ctx             context.Context
	cancel          context.CancelFunc
	h               host.Host
	allowLoopback   bool
	enableIPv4      bool
	enableIPv6      bool
	forceRelay      bool
	strictDirectUDP bool
	forceDCUtR      bool
	relayAddrs      []string // reserved /p2p-circuit multiaddrs

	mu            sync.Mutex
	streams       map[peer.ID]network.Stream
	inbox         map[peer.ID]chan []byte
	lastActivity  map[peer.ID]time.Time
	monitors      map[peer.ID]*peerMonitor
	monitorFaults []peer.ID
	pingsSent     uint64
	pingsSkipped  uint64
}

var ( // for openGP we only need one nodeInstance for a process but since its a vendor code we support generic
	instMu  sync.Mutex
	nextID  = 1
	instMap = make(map[int]*nodeInstance)
)

func getInst(handle int) *nodeInstance {
	instMu.Lock()
	defer instMu.Unlock()
	return instMap[handle]
}

func (n *nodeInstance) getInbox(pid peer.ID) chan []byte {
	n.mu.Lock()
	defer n.mu.Unlock()
	ch, ok := n.inbox[pid]
	if !ok {
		ch = make(chan []byte, 64)
		n.inbox[pid] = ch
	}
	return ch
}

type activityReader struct {
	r         io.Reader
	n         *nodeInstance
	remotePID peer.ID
	lastTouch time.Time
}

func (a *activityReader) Read(p []byte) (int, error) {
	k, err := a.r.Read(p)
	if k > 0 {
		now := time.Now()
		// Throttle lock updates during large relayed prefills while still proving the peer
		// is actively streaming bytes so peer_ping_timeout cannot false-fire mid-frame.
		if a.lastTouch.IsZero() || now.Sub(a.lastTouch) >= 250*time.Millisecond {
			a.lastTouch = now
			a.n.mu.Lock()
			if a.n.lastActivity != nil {
				a.n.lastActivity[a.remotePID] = now
			}
			a.n.mu.Unlock()
		}
	}
	return k, err
}

func (n *nodeInstance) handleStream(s network.Stream) {
	remotePID := s.Conn().RemotePeer()
	ch := n.getInbox(remotePID)
	reader := &activityReader{
		r:         bufio.NewReaderSize(s, 64*1024),
		n:         n,
		remotePID: remotePID,
	}
	var lenBuf [4]byte

	defer s.Close()
	for {
		if _, err := io.ReadFull(reader, lenBuf[:]); err != nil {
			return
		}
		frameLen := binary.BigEndian.Uint32(lenBuf[:])
		if frameLen == 0 || frameLen > maxFrameBytes {
			return
		}
		payload := make([]byte, frameLen)
		if _, err := io.ReadFull(reader, payload); err != nil {
			return
		}
		n.mu.Lock()
		if n.lastActivity != nil {
			n.lastActivity[remotePID] = time.Now()
		}
		n.mu.Unlock()
		select {
		case ch <- payload:
		case <-n.ctx.Done():
			return
		}
	}
}

func splitCSV(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	parts := strings.Split(s, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func isLinkLocalOrLoopback(addr ma.Multiaddr, allowLoopback bool) bool {
	if ip4, err := addr.ValueForProtocol(ma.P_IP4); err == nil {
		ip := net.ParseIP(ip4)
		if ip == nil {
			return true
		}
		if ip.IsLoopback() && !allowLoopback {
			return true
		}
		if ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() {
			return true
		}
	}
	if ip6, err := addr.ValueForProtocol(ma.P_IP6); err == nil {
		ip := net.ParseIP(ip6)
		if ip == nil {
			return true
		}
		if ip.IsLoopback() && !allowLoopback {
			return true
		}
		if ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() {
			return true
		}
	}
	return false
}

func isPrivateOrVirtualIP(addr ma.Multiaddr) bool {
	if ip4, err := addr.ValueForProtocol(ma.P_IP4); err == nil {
		ip := net.ParseIP(ip4)
		if ip == nil {
			return true
		}
		if ip.IsPrivate() {
			return true
		}
		if v4 := ip.To4(); v4 != nil && v4[0] == 100 && v4[1] >= 64 && v4[1] <= 127 {
			return true // CGNAT / Tailscale 100.64.0.0/10
		}
	}
	if ip6, err := addr.ValueForProtocol(ma.P_IP6); err == nil {
		ip := net.ParseIP(ip6)
		if ip == nil || ip.IsPrivate() {
			return true // fc00::/7 ULA (e.g. Tailscale fd7a::)
		}
	}
	return false
}

// here CSV is the wire format which is used across C <-> Go Bridge : CSV -  comma-separated string
//
//export opengp_libp2p_init
func opengp_libp2p_init(listenAddrsCSV *C.char, relayAddrsCSV *C.char, enableHolePunching C.int, allowLoopback C.int, enableIPv4 C.int, forceRelay C.int, strictDirectUDP C.int, enableIPv6 C.int, forceDCUtR C.int) C.int { // here the return integer value will act as a Nodeinstance descriptor which is given to openGP
	listenList := splitCSV(C.GoString(listenAddrsCSV))
	relayList := splitCSV(C.GoString(relayAddrsCSV))
	allowLo := allowLoopback != 0
	useV4 := enableIPv4 != 0
	useV6 := enableIPv6 != 0
	if !useV4 && !useV6 {
		useV6 = true
	}
	strictRelay := forceRelay != 0
	fDCUtR := forceDCUtR != 0 && !strictRelay
	strictUDP := strictDirectUDP != 0 && !strictRelay
	holePunch := (enableHolePunching != 0 || strictUDP || fDCUtR) && !strictRelay

	if len(listenList) == 0 {
		if useV6 {
			listenList = append(listenList, "/ip6/::/udp/0/quic-v1", "/ip6/::/tcp/0")
		}
		if useV4 {
			listenList = append(listenList, "/ip4/0.0.0.0/udp/0/quic-v1", "/ip4/0.0.0.0/tcp/0")
		}
	}

	var staticRelays []peer.AddrInfo
	for _, rstr := range relayList {
		maddr, err := ma.NewMultiaddr(rstr)
		if err != nil {
			fmt.Printf("[libp2p] Warning: invalid relay multiaddr '%s': %v\n", rstr, err)
			continue
		}
		info, err := peer.AddrInfoFromP2pAddr(maddr)
		if err != nil {
			fmt.Printf("[libp2p] Warning: invalid relay peer info '%s': %v\n", rstr, err)
			continue
		}
		staticRelays = append(staticRelays, *info)
	}

	opts := []libp2p.Option{
		libp2p.ListenAddrStrings(listenList...),
		libp2p.Transport(libp2pquic.NewTransport),
		libp2p.Transport(tcp.NewTCPTransport),
		libp2p.EnableRelay(),
		libp2p.Ping(true),
	}
	if !strictRelay {
		opts = append(opts, libp2p.NATPortMap())
	}
	if holePunch {
		opts = append(opts, libp2p.EnableHolePunching(holepunch.WithTracer(&dcutrTracer{})))
	}
	if len(staticRelays) > 0 {
		opts = append(opts, libp2p.EnableAutoRelayWithStaticRelays(staticRelays))
	}

	h, err := libp2p.New(opts...)
	if err != nil {
		fmt.Printf("[-] [libp2p] failed to create host: %v\n", err)
		return -1
	}

	ctx, cancel := context.WithCancel(context.Background())
	inst := &nodeInstance{
		ctx:             ctx,
		cancel:          cancel,
		h:               h,
		allowLoopback:   allowLo,
		enableIPv4:      useV4,
		enableIPv6:      useV6,
		forceRelay:      strictRelay,
		strictDirectUDP: strictUDP,
		forceDCUtR:      fDCUtR,
		streams:         make(map[peer.ID]network.Stream),
		inbox:           make(map[peer.ID]chan []byte),
		lastActivity:    make(map[peer.ID]time.Time),
		monitors:        make(map[peer.ID]*peerMonitor),
	}

	h.SetStreamHandler(actProtocol, inst.handleStream)

	// Explicitly connect and reserve slots on configured Circuit Relay v2 servers
	for _, rinfo := range staticRelays {
		rctx, rcancel := context.WithTimeout(ctx, 8*time.Second)
		if err := h.Connect(rctx, rinfo); err != nil {
			fmt.Printf("[libp2p] Warning: failed to connect to relay %s: %v\n", rinfo.ID, err)
			rcancel()
			continue
		}
		res, err := client.Reserve(rctx, h, rinfo)
		rcancel()
		if err != nil {
			fmt.Printf("[libp2p] Warning: failed to reserve slot on relay %s: %v\n", rinfo.ID, err)
			continue
		}
		for _, ra := range rinfo.Addrs {
			circuitStr := fmt.Sprintf("%s/p2p/%s/p2p-circuit/p2p/%s", ra.String(), rinfo.ID.String(), h.ID().String())
			inst.relayAddrs = append(inst.relayAddrs, circuitStr)
		}
		fmt.Printf("[libp2p] Reserved Circuit Relay v2 slot on %s (expires=%s)\n",
			rinfo.ID.String(), res.Expiration.Format(time.Kitchen))
	}
	if strictRelay && len(inst.relayAddrs) == 0 {
		fmt.Printf("[libp2p] Warning: force_relay=true but no Circuit Relay v2 slots were reserved!\n")
	}

	if holePunch && len(inst.relayAddrs) > 0 {
		readyStart := time.Now()
		readyDeadline := readyStart.Add(4000 * time.Millisecond)
		dcutrReady := false
		for time.Now().Before(readyDeadline) {
			for _, p := range h.Mux().Protocols() {
				if p == holepunch.Protocol {
					dcutrReady = true
					break
				}
			}
			if dcutrReady {
				time.Sleep(100 * time.Millisecond) // allow newHolePuncher to attach network notifiee
				break
			}
			time.Sleep(50 * time.Millisecond)
		}
		if dcutrReady {
			fmt.Printf("[libp2p] DCUtR ready (%dms)\n", time.Since(readyStart).Milliseconds())
		} else {
			fmt.Printf("[libp2p] Warning: DCUtR not ready after 4000ms (no public address observed via Identify)\n")
		}
	}

	instMu.Lock()
	id := nextID
	nextID++ // eventhough opengp uses one nodeinstance . i has written to manage multiple host to bring generic behaviour
	instMap[id] = inst
	instMu.Unlock()

	fmt.Printf("[libp2p] Host ready: peer_id=%s (quic-v1+tcp, hole_punch=%v, ipv4=%v, ipv6=%v, force_relay=%v, strict_direct_udp=%v, force_dcutr=%v, relays=%d)\n",
		h.ID().String(), holePunch, useV4, useV6, strictRelay, strictUDP, fDCUtR, len(inst.relayAddrs))
	return C.int(id)
}

//export opengp_libp2p_get_peer_id
func opengp_libp2p_get_peer_id(handle C.int) *C.char {
	inst := getInst(int(handle))
	if inst == nil {
		return nil
	}
	return C.CString(inst.h.ID().String())
}

//export opengp_libp2p_get_addrs
func opengp_libp2p_get_addrs(handle C.int) *C.char {
	inst := getInst(int(handle))
	if inst == nil {
		return nil
	}
	pid := inst.h.ID().String()
	seen := make(map[string]bool)
	var ipv6Quic, ipv4Quic, otherDirect []string

	if !inst.forceRelay && !inst.forceDCUtR {
		for _, a := range inst.h.Addrs() {
			if isLinkLocalOrLoopback(a, inst.allowLoopback) {
				continue
			}
			if !inst.enableIPv4 {
				if _, err := a.ValueForProtocol(ma.P_IP4); err == nil {
					continue
				}
			}
			if !inst.enableIPv6 {
				if _, err := a.ValueForProtocol(ma.P_IP6); err == nil {
					continue
				}
			}
			s := a.String()
			if inst.strictDirectUDP {
				if isPrivateOrVirtualIP(a) || !strings.Contains(s, "/udp/") {
					continue
				}
			}
			full := fmt.Sprintf("%s/p2p/%s", s, pid)
			if seen[full] {
				continue
			}
			seen[full] = true
			if strings.HasPrefix(s, "/ip6/") && strings.Contains(s, "/quic") {
				ipv6Quic = append(ipv6Quic, full)
			} else if strings.HasPrefix(s, "/ip4/") && strings.Contains(s, "/quic") {
				ipv4Quic = append(ipv4Quic, full)
			} else {
				otherDirect = append(otherDirect, full)
			}
		}
	}

	out := make([]string, 0, len(ipv6Quic)+len(ipv4Quic)+len(otherDirect)+len(inst.relayAddrs))
	out = append(out, ipv6Quic...)
	out = append(out, ipv4Quic...)
	out = append(out, otherDirect...)
	for _, ra := range inst.relayAddrs {
		if !seen[ra] {
			seen[ra] = true
			out = append(out, ra)
		}
	}
	return C.CString(strings.Join(out, ","))
}

//export opengp_libp2p_connect
func opengp_libp2p_connect(handle C.int, peerAddrsCSV *C.char, timeoutMS C.int, outPeerID *C.char, outPeerIDLen C.int) C.int {
	inst := getInst(int(handle))
	if inst == nil {
		return -1
	}

	rawList := splitCSV(C.GoString(peerAddrsCSV))
	if len(rawList) == 0 {
		return -1
	}

	var targetPID peer.ID
	var directAddrs []ma.Multiaddr
	var relayAddrs []ma.Multiaddr

	for _, s := range rawList {
		maddr, err := ma.NewMultiaddr(s)
		if err != nil {
			continue
		}
		info, err := peer.AddrInfoFromP2pAddr(maddr)
		if err != nil {
			continue
		}
		if targetPID == "" {
			targetPID = info.ID
		} else if targetPID != info.ID {
			continue
		}
		for _, a := range info.Addrs {
			if strings.Contains(a.String(), "/p2p-circuit") {
				relayAddrs = append(relayAddrs, a)
			} else {
				directAddrs = append(directAddrs, a)
			}
		}
	}
	if targetPID == "" {
		return -1
	}

	if timeoutMS <= 0 {
		timeoutMS = 10000
	}
	tmo := time.Duration(timeoutMS) * time.Millisecond

	{
		var filtered []ma.Multiaddr
		for _, a := range directAddrs {
			if !inst.enableIPv4 {
				if _, err := a.ValueForProtocol(ma.P_IP4); err == nil {
					continue
				}
			}
			if !inst.enableIPv6 {
				if _, err := a.ValueForProtocol(ma.P_IP6); err == nil {
					continue
				}
			}
			if inst.strictDirectUDP && (!strings.Contains(a.String(), "/udp/") || isPrivateOrVirtualIP(a)) {
				continue
			}
			filtered = append(filtered, a)
		}
		directAddrs = filtered
	}

	// 1. Try direct addresses first (IPv6 QUIC -> IPv4 QUIC -> TCP) unless forceRelay or forceDCUtR is enabled
	connected := false
	if !inst.forceRelay && !inst.forceDCUtR && len(directAddrs) > 0 {
		dctx, dcancel := context.WithTimeout(inst.ctx, tmo)
		err := inst.h.Connect(dctx, peer.AddrInfo{ID: targetPID, Addrs: directAddrs})
		dcancel()
		if err == nil {
			if inst.strictDirectUDP {
				for _, c := range inst.h.Network().ConnsToPeer(targetPID) {
					r := c.RemoteMultiaddr().String()
					if !strings.Contains(r, "/p2p-circuit") && strings.Contains(r, "/udp/") {
						connected = true
						break
					}
				}
			} else {
				connected = true
			}
		}
	}

	// 2. Fallback to Circuit Relay v2 (+ automatic DCUtR direct hole-punch upgrade when not forceRelay)
	if !connected && len(relayAddrs) > 0 {
		rctx, rcancel := context.WithTimeout(network.WithAllowLimitedConn(inst.ctx, "opengp"), tmo)
		err := inst.h.Connect(rctx, peer.AddrInfo{ID: targetPID, Addrs: relayAddrs})
		rcancel()
		if err != nil {
			fmt.Printf("[-] [libp2p] failed to connect to %s (direct + relay): %v\n", targetPID, err)
			return -1
		}
		connected = true
		if inst.strictDirectUDP {
			// Wait up to 10000ms for DCUtR to upgrade from relay to direct UDP/QUIC
			var directUDPPath string
			waitStart := time.Now()
			deadline := waitStart.Add(10000 * time.Millisecond)
			for time.Now().Before(deadline) {
				for _, c := range inst.h.Network().ConnsToPeer(targetPID) {
					r := c.RemoteMultiaddr().String()
					if !strings.Contains(r, "/p2p-circuit") && strings.Contains(r, "/udp/") {
						if !inst.enableIPv6 && strings.HasPrefix(r, "/ip6/") {
							continue
						}
						if !inst.enableIPv4 && strings.HasPrefix(r, "/ip4/") {
							continue
						}
						directUDPPath = r
						break
					}
				}
				if directUDPPath != "" {
					break
				}
				time.Sleep(100 * time.Millisecond)
			}
			if directUDPPath == "" {
				for _, c := range inst.h.Network().ConnsToPeer(targetPID) {
					_ = c.Close()
				}
				fmt.Printf("[-] [libp2p] strict_direct_udp: DCUtR UDP hole punch failed for %s (refusing relay fallback)\n", targetPID)
				return -1
			}
			// Close any relayed connections so 100% of activation data flows over direct UDP
			for _, c := range inst.h.Network().ConnsToPeer(targetPID) {
				if strings.Contains(c.RemoteMultiaddr().String(), "/p2p-circuit") {
					_ = c.Close()
				}
			}
			fmt.Printf("[libp2p] Direct UDP hole punch succeeded to %s via %s (%dms)\n",
				targetPID.String(), directUDPPath, time.Since(waitStart).Milliseconds())
		} else if !inst.forceRelay {
			// Brief pause to let DCUtR upgrade from relayed to direct QUIC if possible
			time.Sleep(300 * time.Millisecond)
		}
	}

	if !connected {
		fmt.Printf("[-] [libp2p] failed to connect to %s\n", targetPID)
		return -1
	}

	// Report chosen transport path
	conns := inst.h.Network().ConnsToPeer(targetPID)
	bestPath := "unknown"
	for _, c := range conns {
		r := c.RemoteMultiaddr().String()
		bestPath = r
		if !strings.Contains(r, "/p2p-circuit") {
			break
		}
	}
	fmt.Printf("[libp2p] Connected to %s via %s\n", targetPID.String(), bestPath)

	// Write peer ID string back to caller buffer
	if outPeerID != nil && outPeerIDLen > 0 {
		pidBytes := []byte(targetPID.String())
		n := len(pidBytes)
		if n >= int(outPeerIDLen) {
			n = int(outPeerIDLen) - 1
		}
		dst := unsafe.Slice((*byte)(unsafe.Pointer(outPeerID)), int(outPeerIDLen))
		copy(dst[:n], pidBytes[:n])
		dst[n] = 0
	}
	return 0
}

func (n *nodeInstance) getOrOpenStream(pid peer.ID, timeout time.Duration) (network.Stream, error) {
	n.mu.Lock()
	if s, ok := n.streams[pid]; ok {
		n.mu.Unlock()
		return s, nil
	}
	n.mu.Unlock()

	baseCtx := n.ctx
	if !n.strictDirectUDP {
		baseCtx = network.WithAllowLimitedConn(n.ctx, "opengp")
	}
	sctx, cancel := context.WithTimeout(baseCtx, timeout)
	defer cancel()
	s, err := n.h.NewStream(sctx, pid, actProtocol)
	if err != nil {
		return nil, err
	}

	n.mu.Lock()
	if old, ok := n.streams[pid]; ok {
		_ = old.Close()
	}
	n.streams[pid] = s
	n.mu.Unlock()
	return s, nil
}

//export opengp_libp2p_send
func opengp_libp2p_send(handle C.int, peerIDCStr *C.char, data *C.uint8_t, length C.int, timeoutMS C.int) C.int {
	inst := getInst(int(handle))
	if inst == nil || data == nil || length <= 0 || length > maxFrameBytes {
		return -1
	}
	pid, err := peer.Decode(C.GoString(peerIDCStr))
	if err != nil {
		return -1
	}
	if timeoutMS <= 0 {
		timeoutMS = 30000
	}
	tmo := time.Duration(timeoutMS) * time.Millisecond
	// Coalesce 4-byte length prefix + payload into a single frame write
	n := int(length)
	frame := make([]byte, 4+n)
	binary.BigEndian.PutUint32(frame[:4], uint32(n))
	copy(frame[4:], unsafe.Slice((*byte)(unsafe.Pointer(data)), n))

	for attempt := 0; attempt < 2; attempt++ {
		s, err := inst.getOrOpenStream(pid, tmo)
		if err != nil {
			return -1
		}
		_ = s.SetWriteDeadline(time.Now().Add(tmo))
		if _, err := s.Write(frame); err == nil {
			return 0
		}
		// Stream broke (e.g., upgraded from relay to direct) — drop and retry once
		inst.mu.Lock()
		if cur, ok := inst.streams[pid]; ok && cur == s {
			delete(inst.streams, pid)
		}
		inst.mu.Unlock()
		_ = s.Reset()
	}
	return -1
}

//export opengp_libp2p_recv
func opengp_libp2p_recv(handle C.int, expectedPeerIDCStr *C.char, outBuf **C.uint8_t, outLen *C.int, timeoutMS C.int) C.int {
	inst := getInst(int(handle))
	if inst == nil || outBuf == nil || outLen == nil {
		return -1
	}
	*outBuf = nil
	*outLen = 0

	pid, err := peer.Decode(C.GoString(expectedPeerIDCStr))
	if err != nil {
		return -1
	}
	ch := inst.getInbox(pid)

	var payload []byte
	if timeoutMS < 0 {
		select {
		case payload = <-ch:
		case <-inst.ctx.Done():
			return -1
		}
	} else {
		timer := time.NewTimer(time.Duration(timeoutMS) * time.Millisecond)
		defer timer.Stop()
		select {
		case payload = <-ch:
		case <-timer.C:
			return 1 // clean timeout
		case <-inst.ctx.Done():
			return -1
		}
	}

	if len(payload) == 0 {
		return 0
	}
	mem := C.malloc(C.size_t(len(payload)))
	if mem == nil {
		return -1
	}
	dst := unsafe.Slice((*byte)(mem), len(payload))
	copy(dst, payload)
	*outBuf = (*C.uint8_t)(mem)
	*outLen = C.int(len(payload))
	return 0
}

//export opengp_libp2p_reset_streams
func opengp_libp2p_reset_streams(handle C.int) {
	inst := getInst(int(handle))
	if inst == nil {
		return
	}
	inst.mu.Lock()
	for pid, m := range inst.monitors {
		m.cancel()
		delete(inst.monitors, pid)
	}
	inst.monitorFaults = nil
	for pid, s := range inst.streams {
		_ = s.Close()
		delete(inst.streams, pid)
	}
	for pid, ch := range inst.inbox {
		for {
			select {
			case <-ch:
			default:
				goto drained
			}
		}
	drained:
		delete(inst.inbox, pid)
	}
	inst.mu.Unlock()
}

//export opengp_libp2p_close
func opengp_libp2p_close(handle C.int) {
	instMu.Lock()
	inst, ok := instMap[int(handle)]
	if ok {
		delete(instMap, int(handle))
	}
	instMu.Unlock()
	if !ok || inst == nil {
		return
	}
	inst.cancel()
	inst.mu.Lock()
	for pid, m := range inst.monitors {
		m.cancel()
		delete(inst.monitors, pid)
	}
	for pid, s := range inst.streams {
		_ = s.Close()
		delete(inst.streams, pid)
	}
	inst.mu.Unlock()
	_ = inst.h.Close()
}

//export opengp_libp2p_start_peer_monitor
func opengp_libp2p_start_peer_monitor(handle C.int, peerIDCStr *C.char, intervalMS C.int, timeoutMS C.int) C.int {
	inst := getInst(int(handle))
	if inst == nil || peerIDCStr == nil {
		return -1
	}
	pid, err := peer.Decode(C.GoString(peerIDCStr))
	if err != nil {
		return -1
	}
	if intervalMS <= 0 {
		intervalMS = 1000
	}
	if timeoutMS <= 0 {
		timeoutMS = 5000
	}
	interval := time.Duration(intervalMS) * time.Millisecond
	timeout := time.Duration(timeoutMS) * time.Millisecond

	monCtx, monCancel := context.WithCancel(inst.ctx)
	inst.mu.Lock()
	if old, ok := inst.monitors[pid]; ok {
		old.cancel()
	}
	inst.monitors[pid] = &peerMonitor{cancel: monCancel}
	inst.lastActivity[pid] = time.Now()
	inst.mu.Unlock()

	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-monCtx.Done():
				return
			case <-ticker.C:
				inst.mu.Lock()
				last, ok := inst.lastActivity[pid]
				if !ok {
					last = time.Now()
					inst.lastActivity[pid] = last
				}
				inst.mu.Unlock()

				idle := time.Since(last)
				if idle < interval {
					// Activity-gated: real OpenGP traffic/ACK arrived recently — skip redundant ping!
					atomic.AddUint64(&inst.pingsSkipped, 1)
					continue
				}
				if idle >= timeout {
					inst.mu.Lock()
					inst.monitorFaults = append(inst.monitorFaults, pid)
					delete(inst.monitors, pid)
					inst.mu.Unlock()
					return
				}

				rem := timeout - idle
				pctx, pcancel := context.WithTimeout(monCtx, rem)
				atomic.AddUint64(&inst.pingsSent, 1)
				resCh := ping.Ping(pctx, inst.h, pid)
				select {
				case <-monCtx.Done():
					pcancel()
					return
				case res, ok := <-resCh:
					pcancel()
					if ok && res.Error == nil {
						inst.mu.Lock()
						inst.lastActivity[pid] = time.Now()
						inst.mu.Unlock()
					}
				}

				inst.mu.Lock()
				lastAfter := inst.lastActivity[pid]
				inst.mu.Unlock()
				if time.Since(lastAfter) >= timeout {
					inst.mu.Lock()
					inst.monitorFaults = append(inst.monitorFaults, pid)
					delete(inst.monitors, pid)
					inst.mu.Unlock()
					return
				}
			}
		}
	}()
	return 0
}

//export opengp_libp2p_stop_peer_monitor
func opengp_libp2p_stop_peer_monitor(handle C.int, peerIDCStr *C.char) {
	inst := getInst(int(handle))
	if inst == nil || peerIDCStr == nil {
		return
	}
	pid, err := peer.Decode(C.GoString(peerIDCStr))
	if err != nil {
		return
	}
	inst.mu.Lock()
	if m, ok := inst.monitors[pid]; ok {
		m.cancel()
		delete(inst.monitors, pid)
	}
	inst.mu.Unlock()
}

//export opengp_libp2p_stop_all_peer_monitors
func opengp_libp2p_stop_all_peer_monitors(handle C.int) {
	inst := getInst(int(handle))
	if inst == nil {
		return
	}
	inst.mu.Lock()
	for pid, m := range inst.monitors {
		m.cancel()
		delete(inst.monitors, pid)
	}
	inst.monitorFaults = nil
	inst.mu.Unlock()
}

//export opengp_libp2p_poll_peer_fault
func opengp_libp2p_poll_peer_fault(handle C.int, outPeerID *C.char, outPeerIDLen C.int) C.int {
	inst := getInst(int(handle))
	if inst == nil || outPeerID == nil || outPeerIDLen <= 0 {
		return 0
	}
	inst.mu.Lock()
	if len(inst.monitorFaults) == 0 {
		inst.mu.Unlock()
		return 0
	}
	pid := inst.monitorFaults[0]
	inst.monitorFaults = inst.monitorFaults[1:]
	inst.mu.Unlock()

	s := pid.String()
	maxCopy := int(outPeerIDLen) - 1
	if len(s) > maxCopy {
		s = s[:maxCopy]
	}
	dst := unsafe.Slice((*byte)(unsafe.Pointer(outPeerID)), int(outPeerIDLen))
	copy(dst, s)
	dst[len(s)] = 0
	return 1
}

//export opengp_libp2p_get_ping_stats
func opengp_libp2p_get_ping_stats(handle C.int, outSent *C.uint64_t, outSkipped *C.uint64_t) {
	inst := getInst(int(handle))
	if inst == nil {
		return
	}
	if outSent != nil {
		*outSent = C.uint64_t(atomic.LoadUint64(&inst.pingsSent))
	}
	if outSkipped != nil {
		*outSkipped = C.uint64_t(atomic.LoadUint64(&inst.pingsSkipped))
	}
}

//export opengp_libp2p_reconnect_peer
func opengp_libp2p_reconnect_peer(handle C.int, peerIDCStr *C.char, peerAddrsCSV *C.char, timeoutMS C.int) C.int {
	inst := getInst(int(handle))
	if inst == nil || peerIDCStr == nil || peerAddrsCSV == nil {
		return -1
	}
	pid, err := peer.Decode(C.GoString(peerIDCStr))
	if err != nil {
		return -1
	}
	inst.mu.Lock()
	if s, ok := inst.streams[pid]; ok {
		_ = s.Reset()
		delete(inst.streams, pid)
	}
	inst.mu.Unlock()
	_ = inst.h.Network().ClosePeer(pid)

	var outBuf [256]C.char
	rc := opengp_libp2p_connect(handle, peerAddrsCSV, timeoutMS, &outBuf[0], C.int(len(outBuf)))
	if rc == 0 {
		inst.mu.Lock()
		inst.lastActivity[pid] = time.Now()
		inst.mu.Unlock()
	}
	return rc
}

func main() {}

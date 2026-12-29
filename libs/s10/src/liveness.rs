use std::{
    net::{Ipv4Addr, SocketAddr, SocketAddrV4},
    time::Duration,
};

#[cfg(feature = "stellarator")]
use stellarator::{io::AsyncRead, net};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::OnceCell,
};

pub async fn serve_tokio() -> std::io::Result<u16> {
    static PORT: OnceCell<u16> = OnceCell::const_new();

    // Only need to run one instance of the liveness server
    PORT.get_or_try_init(|| async move {
        let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
        let listener = tokio::net::TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        let port = local_addr.port();
        tokio::spawn(async move {
            tracing::debug!("Serving liveness on {}", local_addr);
            loop {
                let mut stream = match listener.accept().await {
                    Ok((stream, _)) => stream,
                    Err(err) => {
                        tracing::error!("Error accepting connection: {}", err);
                        break;
                    }
                };
                tokio::spawn(async move {
                    let mut i = 0u64;
                    loop {
                        let buf = i.to_be_bytes().to_vec();
                        let result = stream.write_all(&buf).await;
                        if let Err(err) = result {
                            tracing::debug!("Error writing to socket: {}", err);
                            break;
                        }
                        i += 1;
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                });
            }
        });
        Ok(port)
    })
    .await
    .copied()
}

pub async fn monitor_tokio(port: u16) {
    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    tracing::debug!("Monitoring liveness on {}", addr);

    const MAX_RETRIES: u32 = 10;
    const INITIAL_DELAY_MS: u64 = 10;

    let mut retries = 0;
    let mut delay_ms = INITIAL_DELAY_MS;

    let mut stream = loop {
        match TcpStream::connect(addr).await {
            Ok(stream) => break stream,
            Err(err) => {
                retries += 1;
                if retries > MAX_RETRIES {
                    tracing::error!(
                        "Failed to connect to liveness server after {} retries: {}",
                        MAX_RETRIES,
                        err
                    );
                    std::process::exit(1);
                }
                tracing::debug!(
                    "Retrying liveness connection in {}ms (attempt {}/{})",
                    delay_ms,
                    retries,
                    MAX_RETRIES
                );
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                delay_ms = delay_ms.saturating_mul(2).min(500);
            }
        }
    };
    let mut buf = [0u8; 8];
    loop {
        if stream.read_exact(&mut buf).await.is_err() {
            tracing::info!("Liveness server disconnected, terminating");
            std::process::exit(0);
        }
        let i = u64::from_be_bytes(buf);
        tracing::trace!("Received {}", i);
    }
}

#[cfg(feature = "stellarator")]
pub async fn monitor(port: u16) {
    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    tracing::debug!("Monitoring liveness on {}", addr);

    // Retry connection with exponential backoff to handle race with server startup
    const MAX_RETRIES: u32 = 10;
    const INITIAL_DELAY_MS: u64 = 10;

    let mut retries = 0;
    let mut delay_ms = INITIAL_DELAY_MS;

    let stream = loop {
        match net::TcpStream::connect(addr).await {
            Ok(stream) => break stream,
            Err(err) => {
                retries += 1;
                if retries > MAX_RETRIES {
                    tracing::error!(
                        "Failed to connect to liveness server after {} retries: {}",
                        MAX_RETRIES,
                        err
                    );
                    std::process::exit(1);
                }
                tracing::debug!(
                    "Retrying liveness connection in {}ms (attempt {}/{})",
                    delay_ms,
                    retries,
                    MAX_RETRIES
                );
                // Brief blocking sleep is acceptable at startup for retry backoff
                std::thread::sleep(Duration::from_millis(delay_ms));
                delay_ms = delay_ms.saturating_mul(2).min(500); // cap at 500ms
            }
        }
    };
    let mut buf = vec![0u8; 8];
    loop {
        if stellarator::rent!(stream.read_exact(buf).await, buf).is_err() {
            tracing::info!("Liveness server disconnected, terminating");
            std::process::exit(0);
        }
        let i = u64::from_be_bytes(buf.as_slice().try_into().unwrap());
        tracing::trace!("Received {}", i);
    }
}

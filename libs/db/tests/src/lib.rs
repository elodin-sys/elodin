#[cfg(test)]
mod tests {

    use arrow::{
        array::{AsArray, BooleanArray},
        datatypes::Float64Type,
    };
    use elodin_db::{AtomicTimestampExt, DB, Error, Server};

    use impeller::{
        types::{ComponentId, IntoLenPacket, LenPacket, Msg, PrimType, Timestamp},
        vtable::builder::{component, raw_field, raw_table, schema, timestamp, vtable},
    };
    use impeller_stellar::Client;
    use postcard_schema::{Schema, schema::owned::OwnedNamedType};
    use std::{
        collections::{BTreeMap, BTreeSet},
        io::Read,
        net::SocketAddr,
        path::Path,
        sync::Arc,
        time::{Duration, Instant},
    };
    use stellarator::{net::TcpListener, sleep, spawn, struc_con::stellar, test};
    use zerocopy::FromBytes;
    use zerocopy::IntoBytes;

    use impeller_wkt::*;

    async fn setup_test_db() -> Result<(SocketAddr, Arc<DB>), Error> {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let temp_dir = std::env::temp_dir().join(format!("elodin_db_test_{}", fastrand::u64(..)));
        if temp_dir.exists() {
            let _ = std::fs::remove_dir_all(&temp_dir);
        }

        let server = Server::from_listener(listener, temp_dir)?;
        let db = server.db.clone();

        stellar(move || async { server.run().await });

        Ok((addr, db))
    }

    async fn receives_packet(client: &mut Client, timeout: Duration) -> bool {
        futures_lite::future::race(
            async { client.rx.next_grow(vec![0_u8; 256]).await.is_ok() },
            async {
                sleep(timeout).await;
                false
            },
        )
        .await
    }

    /// Round trip on `client`; the server handles a connection's packets in order,
    /// so everything sent before this has been applied when it returns.
    async fn flush(client: &mut Client) {
        client.request(&DumpMetadata).await.unwrap();
    }

    #[test]
    async fn test_connect() {
        let (_client, _db) = setup_test_db().await.unwrap();
    }

    #[test]
    async fn test_read_only_server_rejects_writes_and_stays_open() {
        let temp_dir = std::env::temp_dir().join(format!("elodin_db_ro_{}", fastrand::u64(..)));
        let _ = std::fs::remove_dir_all(&temp_dir);
        let component_id = ComponentId::new("ro.value");
        let data_path = temp_dir.join(component_id.to_string()).join("data");
        {
            let db = DB::create(temp_dir.clone()).unwrap();
            db.with_state_mut(|state| {
                state
                    .insert_component_with_start_timestamp(
                        component_id,
                        elodin_db::ComponentSchema::new(PrimType::U64, &[]),
                        Timestamp(0),
                        &db.path,
                    )
                    .unwrap();
                state
                    .get_component(component_id)
                    .unwrap()
                    .time_series
                    .push_buf(Timestamp(20), &2u64.to_le_bytes())
                    .unwrap();
            });
            db.set_component_metadata(ComponentMetadata {
                component_id,
                name: "ro.value".into(),
                metadata: Default::default(),
            })
            .unwrap();
            db.flush_all().unwrap();
        }
        let data_before = std::fs::read(&data_path).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = Server::from_listener_read_only(listener, &temp_dir).unwrap();
        stellar(move || async { server.run().await });

        let mut client = Client::connect(addr).await.unwrap();
        let metadata = SetComponentMetadata::new(component_id, "hijack");
        client.send((&metadata).with_request_id(7)).await.0.unwrap();
        let err = client.recv::<DumpMetadataResp>(7).await.unwrap_err();
        match err {
            impeller_stellar::Error::Response(response) => {
                assert!(response.description.contains("read-only"), "{response}");
            }
            other => panic!("expected read-only error response, got {other:?}"),
        }

        let config = SetDbConfig {
            recording: Some(false),
            metadata: [("ui.theme".to_string(), "dark".to_string())]
                .into_iter()
                .collect(),
        };
        client.send((&config).with_request_id(9)).await.0.unwrap();
        let err = client.recv::<DumpMetadataResp>(9).await.unwrap_err();
        match err {
            impeller_stellar::Error::Response(response) => {
                assert!(response.description.contains("read-only"), "{response}");
            }
            other => panic!("expected read-only error response, got {other:?}"),
        }

        let mut packet = LenPacket::table([1, 0], 16).with_request_id(8);
        packet.extend_from_slice(&9u64.to_le_bytes());
        packet.extend_aligned(&[42i64]);
        client.send(packet).await.0.unwrap();
        let err = client.recv::<DumpMetadataResp>(8).await.unwrap_err();
        match err {
            impeller_stellar::Error::Response(response) => {
                assert!(response.description.contains("read-only"), "{response}");
            }
            other => panic!("expected read-only error response, got {other:?}"),
        }

        let series = client
            .request(&GetTimeSeries {
                id: [1, 0],
                range: Timestamp(0)..Timestamp(100),
                component_id,
                limit: None,
            })
            .await
            .unwrap();
        assert_eq!(series.timestamps().unwrap(), &[Timestamp(20)]);
        assert_eq!(
            u64::from_le_bytes(series.data().unwrap().try_into().unwrap()),
            2
        );

        client.request(&DumpMetadata).await.unwrap();
        assert_eq!(std::fs::read(&data_path).unwrap(), data_before);
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    async fn test_time_series_predecessor_request() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();
        let component_id = ComponentId::new("predecessor.value");
        client
            .send(&SetComponentMetadata::new(
                component_id,
                "predecessor.value",
            ))
            .await
            .0
            .unwrap();

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable: vtable([raw_field(
                    0,
                    8,
                    timestamp(
                        raw_table(8, 8),
                        schema(PrimType::U64, &[], component(component_id)),
                    ),
                )]),
            })
            .await
            .0
            .unwrap();

        let request = |timestamp| GetTimeSeriesPredecessor {
            id: vtable_id,
            timestamp: Timestamp(timestamp),
            component_id,
        };
        let empty = client.request(&request(10)).await.unwrap();
        assert!(empty.timestamps().unwrap().is_empty());
        assert!(empty.data().unwrap().is_empty());
        let empty_range = client
            .request(&GetTimeSeries {
                id: vtable_id,
                range: Timestamp(0)..Timestamp(10),
                component_id,
                limit: None,
            })
            .await
            .unwrap();
        assert!(empty_range.timestamps().unwrap().is_empty());
        assert!(empty_range.data().unwrap().is_empty());

        for (timestamp, value) in [(20, 2u64), (40, 4u64)] {
            let mut packet = LenPacket::table(vtable_id, 16);
            packet.extend_from_slice(&value.to_le_bytes());
            packet.extend_aligned(&[i64::from(timestamp)]);
            client.send(packet).await.0.unwrap();
        }
        sleep(Duration::from_millis(100)).await;

        for (query, expected_timestamp, expected_value) in [
            (19, None, None),
            (20, Some(20), Some(2u64)),
            (30, Some(20), Some(2u64)),
            (40, Some(40), Some(4u64)),
            (50, Some(40), Some(4u64)),
        ] {
            let response = client.request(&request(query)).await.unwrap();
            assert_eq!(
                response
                    .timestamps()
                    .unwrap()
                    .first()
                    .map(|timestamp| timestamp.0),
                expected_timestamp
            );
            let value = response
                .data()
                .unwrap()
                .get(..8)
                .map(|data| u64::from_le_bytes(data.try_into().unwrap()));
            assert_eq!(value, expected_value);
        }

        for range in [
            Timestamp(0)..Timestamp(19),
            Timestamp(21)..Timestamp(39),
            Timestamp(41)..Timestamp(50),
        ] {
            let response = client
                .request(&GetTimeSeries {
                    id: vtable_id,
                    range,
                    component_id,
                    limit: None,
                })
                .await
                .unwrap();
            assert!(response.timestamps().unwrap().is_empty());
            assert!(response.data().unwrap().is_empty());
        }
    }

    #[test]
    async fn test_silent_connection_does_not_emit_replies_or_errors() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        client
            .send(&ConnectionSettings { silent: true })
            .await
            .0
            .unwrap();
        client.send(&GetDbSettings).await.0.unwrap();
        client.send(LenPacket::table([99, 0], 0)).await.0.unwrap();

        assert!(!receives_packet(&mut client, Duration::from_millis(100)).await);
    }

    #[test]
    async fn test_non_silent_connection_still_emits_error_responses() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        client.send(LenPacket::table([99, 0], 0)).await.0.unwrap();

        assert!(receives_packet(&mut client, Duration::from_secs(10)).await);
    }

    #[test]
    async fn test_send_data() {
        let (addr, db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();
        let vtable = vtable([raw_field(
            0,
            16,
            schema(PrimType::F64, &[2], component("test")),
        )]);
        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable,
            })
            .await
            .0
            .unwrap();
        let mut pkt = LenPacket::table(1u16.to_le_bytes(), 16);
        let floats = [1.0f64, 2.0];
        pkt.extend_aligned(&floats);
        client.send(pkt).await.0.unwrap();
        flush(&mut client).await;
        db.with_state(|state| {
            let c = state
                .get_component(ComponentId::new("test"))
                .expect("missing component");
            let (_, data) = c.time_series.latest().expect("missing latest value");
            assert_eq!(data, floats.as_bytes());
        })
    }

    #[test]
    async fn test_vtable_misaligned_field_rejected() {
        let (_addr, db) = setup_test_db().await.unwrap();
        let acc_cmd_body = ComponentId::new("acc_cmd_body");

        db.with_state_mut(|state| {
            state.set_component_metadata(
                ComponentMetadata {
                    component_id: acc_cmd_body,
                    name: "Acceleration Command (body)".to_string(),
                    metadata: Default::default(),
                },
                &db.path,
            )
        })
        .unwrap();

        let bad = vtable([
            raw_field(
                0,
                8,
                schema(PrimType::U64, &[1], component("time_monotonic")),
            ),
            raw_field(
                96,
                1,
                schema(PrimType::U8, &[1], component("guidance_mode")),
            ),
            raw_field(
                97,
                1,
                schema(PrimType::U8, &[1], component("ap_command_enable")),
            ),
            raw_field(
                98,
                24,
                schema(PrimType::F64, &[3], component("acc_cmd_body")),
            ),
        ]);
        let err = db
            .insert_vtable(VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable: bad,
            })
            .expect_err("misaligned vtable must be rejected at registration");
        let rendered = err.to_string();
        let Error::VtableFieldMisaligned {
            packet_id,
            component_id,
            component_name,
            offset,
            prim_type,
            required_align,
        } = err
        else {
            panic!("unexpected error: {err:?}");
        };
        assert_eq!(packet_id, 1u16.to_le_bytes());
        assert_eq!(component_id, acc_cmd_body);
        assert_eq!(
            component_name,
            Some("Acceleration Command (body)".to_string())
        );
        assert_eq!(offset, 98);
        assert_eq!(prim_type, PrimType::F64);
        assert_eq!(required_align, 8);
        assert!(rendered.contains(&format!("Acceleration Command (body) ({acc_cmd_body})")));
        assert!(rendered.contains("layout misaligned at component"));
        assert!(rendered.contains("check prior fields/padding"));

        let unknown_component = ComponentId::new("unknown_misaligned_component");
        let bad_without_metadata = vtable([raw_field(
            2,
            8,
            schema(
                PrimType::F64,
                &[1],
                component("unknown_misaligned_component"),
            ),
        )]);
        let err = db
            .insert_vtable(VTableMsg {
                id: 3u16.to_le_bytes(),
                vtable: bad_without_metadata,
            })
            .expect_err("misaligned vtable without metadata must be rejected");
        let rendered = err.to_string();
        let Error::VtableFieldMisaligned {
            component_id,
            component_name,
            offset,
            prim_type,
            required_align,
            ..
        } = err
        else {
            panic!("unexpected error: {err:?}");
        };
        assert_eq!(component_id, unknown_component);
        assert_eq!(component_name, None);
        assert_eq!(offset, 2);
        assert_eq!(prim_type, PrimType::F64);
        assert_eq!(required_align, 8);
        let unknown_component = unknown_component.to_string();
        assert_eq!(rendered.matches(&unknown_component).count(), 1);
        assert!(!rendered.contains(&format!("{unknown_component} ({unknown_component})")));
        assert!(rendered.contains("layout misaligned at component"));
        assert!(rendered.contains("check prior fields/padding"));

        let good = vtable([
            raw_field(
                0,
                8,
                schema(PrimType::U64, &[1], component("time_monotonic")),
            ),
            raw_field(
                96,
                24,
                schema(PrimType::F64, &[3], component("acc_cmd_body")),
            ),
            raw_field(
                120,
                1,
                schema(PrimType::U8, &[1], component("guidance_mode")),
            ),
            raw_field(
                121,
                1,
                schema(PrimType::U8, &[1], component("ap_command_enable")),
            ),
        ]);
        db.insert_vtable(VTableMsg {
            id: 2u16.to_le_bytes(),
            vtable: good,
        })
        .expect("aligned vtable must register successfully");
    }

    #[test]
    async fn test_vtable_stream() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut rx_client = Client::connect(addr).await.unwrap();
        let mut tx_client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("temperature");

        let vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(component_id)),
        )]);

        let vtable_id = 1u16.to_le_bytes();
        let msg = VTableMsg {
            id: vtable_id,
            vtable: vtable.clone(),
        };
        let vtable_stream = VTableStream { id: vtable_id };
        // Use rx_client for both VTableMsg and stream so the server processes them
        // in order on the same connection (avoids "invalid msg id" race).
        rx_client.send(&msg).await.0.unwrap();
        let mut sub = rx_client.stream(&vtable_stream).await.unwrap();

        let _writer = spawn(async move {
            for i in 0..=i32::MAX {
                sleep(Duration::from_millis(5)).await;
                let value = i as f64;
                let mut pkt = LenPacket::table(vtable_id, 8);
                pkt.extend_aligned(&[value]);
                tx_client.send(pkt).await.0.unwrap();
            }
        })
        .drop_guard();
        futures_lite::future::race(
            async {
                let StreamReply::VTable(_) = sub.next().await.unwrap() else {
                    panic!("unexpected reply type");
                };
                // Latest-value sampler: writes may coalesce or repeat, but never go backwards.
                let mut last = -1.0;
                for _ in 0..5 {
                    let StreamReply::Table(table) = sub.next().await.unwrap() else {
                        panic!("unexpected reply type");
                    };
                    let value = f64::read_from_bytes(&table.buf[..]).unwrap();
                    assert!(value >= last, "stream went backwards: {value} after {last}");
                    last = value;
                }
            },
            async {
                sleep(Duration::from_secs(10)).await;
                panic!("stream stopped delivering tables");
            },
        )
        .await;
    }

    #[test]
    async fn test_batched_stream_filter_updates_and_late_components() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut writer = Client::connect(addr).await.unwrap();
        let component_a = ComponentId::new("filtered.a");
        let component_b = ComponentId::new("filtered.b");
        let component_c = ComponentId::new("filtered.c");
        send_f64_samples(
            &mut writer,
            component_a,
            "Filtered A",
            [20, 0],
            &[(Timestamp(1), 1.0)],
        )
        .await;
        send_f64_samples(
            &mut writer,
            component_b,
            "Filtered B",
            [21, 0],
            &[(Timestamp(1), 2.0)],
        )
        .await;
        flush(&mut writer).await;

        let stream_id = 42;
        let mut reader = Client::connect(addr).await.unwrap();
        let mut stream = reader
            .stream(&Stream {
                behavior: StreamBehavior::RealTimeBatched,
                id: stream_id,
            })
            .await
            .unwrap();

        let initial = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(initial.vtable.fields.len(), 2);

        stream
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![component_a],
                frequency: Some(60),
            })
            .await
            .0
            .unwrap();
        let filtered = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(filtered.vtable.fields.len(), 1);

        stream
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![component_a, component_c],
                frequency: Some(60),
            })
            .await
            .0
            .unwrap();
        let before_late_registration = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(before_late_registration.vtable.fields.len(), 1);

        send_f64_samples(
            &mut writer,
            component_c,
            "Filtered C",
            [22, 0],
            &[(Timestamp(2), 3.0)],
        )
        .await;
        let after_late_registration = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(after_late_registration.vtable.fields.len(), 2);
    }

    #[test]
    async fn test_batched_stream_republishes_when_filtered_columns_change() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut writer = Client::connect(addr).await.unwrap();
        let mut selected = Vec::new();
        for index in 0_u16..8 {
            let name = format!("layout.selected.{index}");
            let component_id = ComponentId::new(&name);
            send_f64_samples(
                &mut writer,
                component_id,
                &name,
                (100 + index).to_le_bytes(),
                &[(Timestamp(1), f64::from(index))],
            )
            .await;
            selected.push(component_id);
        }
        // In the filter before it has samples, so its arrival changes the
        // sorted column list without a filter update.
        let late = ComponentId::new("layout.selected.late");
        selected.push(late);
        flush(&mut writer).await;

        let stream_id = 46;
        let mut reader = Client::connect(addr).await.unwrap();
        reader
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: selected,
                frequency: None,
            })
            .await
            .0
            .unwrap();
        let mut stream = reader
            .stream(&Stream {
                behavior: StreamBehavior::RealTimeBatched,
                id: stream_id,
            })
            .await
            .unwrap();
        let initial = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(initial.vtable.fields.len(), 8);

        for index in 0_u16..8 {
            let name = format!("layout.unselected.{index}");
            send_f64_samples(
                &mut writer,
                ComponentId::new(&name),
                &name,
                (200 + index).to_le_bytes(),
                &[(Timestamp(2 + i64::from(index)), 100.0 + f64::from(index))],
            )
            .await;
            flush(&mut writer).await;
            let republished = futures_lite::future::race(
                async {
                    loop {
                        if matches!(stream.next().await.unwrap(), StreamReply::VTable(_)) {
                            break true;
                        }
                    }
                },
                async {
                    sleep(Duration::from_millis(250)).await;
                    false
                },
            )
            .await;
            assert!(
                !republished,
                "unselected component republished the filtered VTable"
            );
        }

        send_f64_samples(
            &mut writer,
            late,
            "layout.selected.late",
            [220, 0],
            &[(Timestamp(20), 9.0)],
        )
        .await;
        flush(&mut writer).await;
        let updated = futures_lite::future::race(
            async {
                loop {
                    if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                        break Some(vtable);
                    }
                }
            },
            async {
                sleep(Duration::from_millis(250)).await;
                None
            },
        )
        .await;
        let updated = updated.expect("selected column arrived without a new VTable");
        assert_eq!(updated.vtable.fields.len(), 9);
    }

    #[test]
    async fn test_batched_stream_sends_metadata_that_arrives_after_the_table() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut reader = Client::connect(addr).await.unwrap();
        let mut stream = reader
            .stream(&Stream {
                behavior: StreamBehavior::RealTimeBatched,
                id: 43,
            })
            .await
            .unwrap();

        // The table first, as `init_world` sends it; the DB names the component by ID.
        let component_id = ComponentId::new("late.named");
        let mut writer = Client::connect(addr).await.unwrap();
        let vtable_id = [23, 0];
        writer
            .send(&VTableMsg {
                id: vtable_id,
                vtable: vtable([raw_field(
                    0,
                    8,
                    timestamp(
                        raw_table(8, 8),
                        schema(PrimType::F64, &[], component(component_id)),
                    ),
                )]),
            })
            .await
            .0
            .unwrap();
        let mut sample = LenPacket::table(vtable_id, 16);
        sample.extend_from_slice(&1.0f64.to_le_bytes());
        sample.extend_aligned(&[1i64]);
        writer.send(sample).await.0.unwrap();
        sleep(Duration::from_millis(100)).await;
        // No sample follows: the name alone must reach the stream.
        writer
            .send(&SetComponentMetadata::new(component_id, "late.named"))
            .await
            .0
            .unwrap();

        let named = futures_lite::future::race(
            async {
                loop {
                    if let StreamReply::ComponentMetadata(metadata) = stream.next().await.unwrap()
                        && metadata.component_id == component_id
                        && metadata.name == "late.named"
                    {
                        break true;
                    }
                }
            },
            async {
                sleep(Duration::from_secs(5)).await;
                false
            },
        )
        .await;
        assert!(named, "the stream never sent the component's name");
    }

    #[test]
    async fn test_batched_stream_filter_survives_reconnect() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut writer = Client::connect(addr).await.unwrap();
        let component_a = ComponentId::new("reconnect.a");
        let component_b = ComponentId::new("reconnect.b");
        send_f64_samples(
            &mut writer,
            component_a,
            "Reconnect A",
            [23, 0],
            &[(Timestamp(1), 1.0)],
        )
        .await;
        send_f64_samples(
            &mut writer,
            component_b,
            "Reconnect B",
            [24, 0],
            &[(Timestamp(1), 2.0)],
        )
        .await;
        flush(&mut writer).await;

        let stream_id = 43;
        {
            let mut reader = Client::connect(addr).await.unwrap();
            let mut stream = reader
                .stream(&Stream {
                    behavior: StreamBehavior::RealTimeBatched,
                    id: stream_id,
                })
                .await
                .unwrap();
            let initial = loop {
                if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                    break vtable;
                }
            };
            assert_eq!(initial.vtable.fields.len(), 2);
            stream
                .send(&SetStreamFilter {
                    id: stream_id,
                    component_ids: vec![component_a],
                    frequency: Some(60),
                })
                .await
                .0
                .unwrap();
            let filtered = loop {
                if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                    break vtable;
                }
            };
            assert_eq!(filtered.vtable.fields.len(), 1);
        }
        sleep(Duration::from_millis(50)).await;

        let mut reader = Client::connect(addr).await.unwrap();
        reader
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![component_a],
                frequency: Some(60),
            })
            .await
            .0
            .unwrap();
        let mut stream = reader
            .stream(&Stream {
                behavior: StreamBehavior::RealTimeBatched,
                id: stream_id,
            })
            .await
            .unwrap();
        let reconnected = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(reconnected.vtable.fields.len(), 1);
    }

    #[test]
    async fn test_batched_stream_filter_empty_selects_nothing() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut writer = Client::connect(addr).await.unwrap();
        let component_a = ComponentId::new("empty.a");
        let component_b = ComponentId::new("empty.b");
        send_f64_samples(
            &mut writer,
            component_a,
            "Empty A",
            [25, 0],
            &[(Timestamp(1), 1.0)],
        )
        .await;
        send_f64_samples(
            &mut writer,
            component_b,
            "Empty B",
            [26, 0],
            &[(Timestamp(1), 2.0)],
        )
        .await;
        flush(&mut writer).await;

        let stream_id = 44;
        let mut reader = Client::connect(addr).await.unwrap();
        reader
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![],
                frequency: Some(60),
            })
            .await
            .0
            .unwrap();
        let mut stream = reader
            .stream(&Stream {
                behavior: StreamBehavior::RealTimeBatched,
                id: stream_id,
            })
            .await
            .unwrap();
        let pending_empty = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(pending_empty.vtable.fields.len(), 0);

        stream
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![component_a],
                frequency: Some(60),
            })
            .await
            .0
            .unwrap();
        let filtered = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(filtered.vtable.fields.len(), 1);

        stream
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![],
                frequency: Some(60),
            })
            .await
            .0
            .unwrap();
        let emptied = loop {
            if let StreamReply::VTable(vtable) = stream.next().await.unwrap() {
                break vtable;
            }
        };
        assert_eq!(emptied.vtable.fields.len(), 0);
    }

    #[test]
    async fn test_batched_stream_filter_without_frequency_keeps_every_update() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut writer = Client::connect(addr).await.unwrap();
        let component_id = ComponentId::new("full_rate.selected");
        let vtable_id = [27, 0];

        writer
            .send(&SetComponentMetadata::new(
                component_id,
                "Full Rate Selected",
            ))
            .await
            .0
            .unwrap();
        writer
            .send(&VTableMsg {
                id: vtable_id,
                vtable: vtable([raw_field(
                    0,
                    8,
                    timestamp(
                        raw_table(8, 8),
                        schema(PrimType::F64, &[], component(component_id)),
                    ),
                )]),
            })
            .await
            .0
            .unwrap();
        sleep(Duration::from_millis(50)).await;

        let mut initial = LenPacket::table(vtable_id, 16);
        initial.extend_from_slice(&0.0_f64.to_le_bytes());
        initial.extend_aligned(&[0_i64]);
        writer.send(initial).await.0.unwrap();
        flush(&mut writer).await;

        let stream_id = 45;
        let mut reader = Client::connect(addr).await.unwrap();
        reader
            .send(&SetStreamFilter {
                id: stream_id,
                component_ids: vec![component_id],
                frequency: None,
            })
            .await
            .0
            .unwrap();
        let mut stream = reader
            .stream(&Stream {
                behavior: StreamBehavior::RealTimeBatched,
                id: stream_id,
            })
            .await
            .unwrap();

        // Consume the stream's initial latest-value table.
        loop {
            if matches!(stream.next().await.unwrap(), StreamReply::Table(_)) {
                break;
            }
        }

        for tick in 1_i64..=20 {
            let timestamp = Timestamp(tick * 1_000);
            let mut packet = LenPacket::table(vtable_id, 16);
            packet.extend_from_slice(&(tick as f64).to_le_bytes());
            packet.extend_aligned(&[timestamp.0]);
            writer.send(packet).await.0.unwrap();

            let observed = loop {
                if let StreamReply::Table(table) = stream.next().await.unwrap() {
                    let bytes: [u8; 8] = table.buf[..8].try_into().unwrap();
                    break Timestamp(i64::from_le_bytes(bytes));
                }
            };
            assert_eq!(observed, timestamp);
        }
    }

    #[test]
    async fn test_dump_metadata() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();
        let component_id = ComponentId::new("test_component");
        let component_metadata = SetComponentMetadata::new(component_id, "Test Component")
            .metadata(
                [("baz".to_string(), "bang".to_string())]
                    .into_iter()
                    .collect(),
            );

        client.send(&component_metadata).await.0.unwrap();
        sleep(Duration::from_millis(100)).await;
        let mut response = client.request(&DumpMetadata).await.unwrap();
        response.component_metadata.sort_by_key(|c| c.component_id);
        assert_eq!(
            response.component_metadata,
            &[ComponentMetadata {
                component_id,
                name: "Test Component".to_string(),
                metadata: [("baz".to_string(), "bang".to_string())]
                    .into_iter()
                    .collect(),
            },]
        )
    }

    #[test]
    async fn test_sql_query() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("cpu_temperature");

        let vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(component_id)),
        )]);

        client
            .send(&SetComponentMetadata::new(component_id, "cpu_temperature"))
            .await
            .0
            .unwrap();

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();

        for i in 0..5 {
            let value = i as f64 * 10.0;
            let mut pkt = LenPacket::table(vtable_id, 8);
            pkt.extend_aligned(&[value]);
            client.send(pkt).await.0.unwrap();
        }

        sleep(Duration::from_millis(100)).await;

        let sql = "SELECT * FROM cpu_temperature";
        let mut stream = client.stream(&SQLQuery(sql.to_string())).await.unwrap();
        let mut batches = vec![];
        loop {
            let msg = stream.next().await.unwrap();
            let Some(batch) = msg.batch else {
                break;
            };
            let mut decoder = arrow::ipc::reader::StreamDecoder::new();
            let mut buffer = arrow::buffer::Buffer::from(batch.into_owned());
            if let Some(batch) = decoder.decode(&mut buffer).unwrap() {
                batches.push(batch);
            }
        }
        let batch = &batches[0];
        let arr = batch
            .column_by_name("cpu_temperature")
            .unwrap()
            .as_fixed_size_list();
        let arr = arr.values();
        let arr = arr.as_primitive::<Float64Type>();
        assert_eq!(arr.values(), &[0.0, 10.0, 20.0, 30.0, 40.0]);
    }

    /// Writes `true` every timestep. Raw `GetTimeSeries` matches; SQL uses Arrow `bool_ref`, which
    /// currently treats each byte as 8 packed bits (first row true, rest false). Fails until fixed.
    #[test]
    async fn test_bool_sql_round_trip_all_true() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("sim.flag_enabled");

        client
            .send(&SetComponentMetadata::new(component_id, "flag_enabled"))
            .await
            .0
            .unwrap();

        // Bool byte, pad to i64, then timestamp (matches `extend_from_slice` + `extend_aligned`).
        let vtable = vtable([raw_field(
            0,
            1,
            timestamp(
                raw_table(8, 8),
                schema(PrimType::Bool, &[], component(component_id)),
            ),
        )]);

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();

        let num_steps: usize = 8;
        for step in 0..num_steps {
            let ts = Timestamp(1000 * (step as i64 + 1));
            let mut pkt = LenPacket::table(vtable_id, 16);
            pkt.extend_from_slice(&[1u8]);
            pkt.extend_aligned(&[ts.0]);
            client.send(pkt).await.0.unwrap();
        }

        sleep(Duration::from_millis(100)).await;

        let query = GetTimeSeries {
            id: vtable_id,
            range: Timestamp(0)..Timestamp(100_000),
            component_id,
            limit: None,
        };
        let ts_reply = client.request(&query).await.unwrap();
        let raw = ts_reply.data().unwrap();
        assert_eq!(raw.len(), num_steps);
        assert!(
            raw.iter().all(|&b| b != 0),
            "on-disk bytes should be non-zero (true) for every sample: {:?}",
            raw
        );

        let sql = "SELECT * FROM flag_enabled";
        let mut stream = client.stream(&SQLQuery(sql.to_string())).await.unwrap();
        let mut batches = vec![];
        loop {
            let msg = stream.next().await.unwrap();
            let Some(batch) = msg.batch else {
                break;
            };
            let mut decoder = arrow::ipc::reader::StreamDecoder::new();
            let mut buffer = arrow::buffer::Buffer::from(batch.into_owned());
            if let Some(batch) = decoder.decode(&mut buffer).unwrap() {
                batches.push(batch);
            }
        }
        let batch = &batches[0];
        let arr = batch
            .column_by_name("flag_enabled")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("flag_enabled should be a boolean column");
        assert_eq!(arr.len(), num_steps);
        for i in 0..num_steps {
            assert!(
                arr.value(i),
                "row {i}: expected true (SQL/Arrow bool decode must match stored bytes)"
            );
        }
    }

    #[test]
    async fn test_get_time_series() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("sensor_data");

        let vtable = vtable([raw_field(
            0,
            8,
            timestamp(
                raw_table(8, 8),
                schema(PrimType::F64, &[], component(component_id)),
            ),
        )]);

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();

        let timestamps = [
            Timestamp(1000),
            Timestamp(2000),
            Timestamp(3000),
            Timestamp(4000),
            Timestamp(5000),
        ];

        for t in &timestamps {
            let mut pkt = LenPacket::table(vtable_id, 8);
            pkt.extend_aligned(&[t.0 as f64]);
            pkt.extend_aligned(&[t.0]);
            sleep(Duration::from_millis(10)).await;
            client.send(pkt).await.0.unwrap();
        }

        sleep(Duration::from_millis(100)).await;

        // Query the time series data
        let query = GetTimeSeries {
            id: vtable_id,
            range: Timestamp(0)..Timestamp(10000),
            component_id,
            limit: Some(256),
        };

        let time_series = client.request(&query).await.unwrap();

        let data = <[f64]>::ref_from_bytes(time_series.data().unwrap()).unwrap();
        assert_eq!(data, &[1000.0, 2000.0, 3000.0, 4000.0, 5000.0]);
        assert_eq!(time_series.timestamps().unwrap(), &timestamps);
    }

    #[test]
    async fn test_get_schema() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("test_component");
        let vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(component_id)),
        )]);

        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable,
            })
            .await
            .0
            .unwrap();

        sleep(Duration::from_millis(50)).await;

        let get_schema = GetSchema { component_id };
        let SchemaMsg(schema) = client.request(&get_schema).await.unwrap();

        assert_eq!(schema.prim_type(), PrimType::F64);
        assert_eq!(schema.shape(), &[1]);
    }

    #[test]
    async fn test_get_component_metadata() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("sensor");
        let metadata = SetComponentMetadata::new(component_id, "Temperature Sensor").metadata(
            [("unit".to_string(), "celsius".to_string())]
                .into_iter()
                .collect(),
        );
        client.send(&metadata).await.0.unwrap();

        sleep(Duration::from_millis(50)).await;

        let get_metadata = GetComponentMetadata { component_id };
        let component_metadata = client.request(&get_metadata).await.unwrap();

        assert_eq!(component_metadata.component_id, component_id);
        assert_eq!(component_metadata.name, "Temperature Sensor");
        assert_eq!(component_metadata.metadata.get("unit").unwrap(), "celsius");
    }

    #[test]
    async fn test_dump_schema() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id1 = ComponentId::new("component1");
        let component_id2 = ComponentId::new("component2");

        let vtable1 = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(component_id1)),
        )]);

        let vtable2 = vtable([raw_field(
            0,
            4,
            schema(PrimType::F32, &[2, 2], component(component_id2)),
        )]);

        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable: vtable1,
            })
            .await
            .0
            .unwrap();

        client
            .send(&VTableMsg {
                id: 2u16.to_le_bytes(),
                vtable: vtable2,
            })
            .await
            .0
            .unwrap();

        sleep(Duration::from_millis(50)).await;

        let resp = client.request(&DumpSchema).await.unwrap();

        assert!(resp.schemas.contains_key(&component_id1));
        assert!(resp.schemas.contains_key(&component_id2));

        let schema1 = &resp.schemas[&component_id1];
        let schema2 = &resp.schemas[&component_id2];

        assert_eq!(schema1.prim_type(), PrimType::F64);
        assert_eq!(schema1.shape(), &[1]);

        assert_eq!(schema2.prim_type(), PrimType::F32);
        assert_eq!(schema2.shape(), &[2, 2]);
    }

    #[test]
    async fn test_dump_time_ranges() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let populated_id = ComponentId::new("populated_metric");
        let empty_id = ComponentId::new("empty_metric");

        let populated_vtable = vtable([raw_field(
            8,
            8,
            timestamp(
                raw_table(0, 8),
                schema(PrimType::F64, &[1], component(populated_id)),
            ),
        )]);
        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable: populated_vtable,
            })
            .await
            .0
            .unwrap();

        let empty_vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(empty_id)),
        )]);
        client
            .send(&VTableMsg {
                id: 2u16.to_le_bytes(),
                vtable: empty_vtable,
            })
            .await
            .0
            .unwrap();

        for (ts, val) in [(1_000i64, 1.0f64), (2_000, 2.0), (5_000, 3.0)] {
            let mut table = LenPacket::table(1u16.to_le_bytes(), 16);
            table.extend_from_slice(&ts.to_le_bytes());
            table.extend_from_slice(&val.to_le_bytes());
            client.send(table).await.0.unwrap();
        }

        sleep(Duration::from_millis(50)).await;

        let resp = client.request(&DumpTimeRanges).await.unwrap();
        assert_eq!(
            resp.ranges.get(&populated_id),
            Some(&ComponentTimeRange {
                min: Timestamp(1_000),
                max: Timestamp(5_000),
                count: 3,
            })
        );
        assert!(!resp.ranges.contains_key(&empty_id));
    }

    #[test]
    async fn test_sql_query_non_blocking_and_lazy_schema() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let metric_id = ComponentId::new("rocket.altitude");
        client
            .send(&SetComponentMetadata::new(metric_id, "rocket.altitude"))
            .await
            .0
            .unwrap();
        let metric_vtable = vtable([raw_field(
            8,
            8,
            timestamp(
                raw_table(0, 8),
                schema(PrimType::F64, &[1], component(metric_id)),
            ),
        )]);
        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable: metric_vtable,
            })
            .await
            .0
            .unwrap();

        for (ts, val) in [(1_000i64, 10.0f64), (2_000, 20.0), (3_000, 30.0)] {
            let mut table = LenPacket::table(1u16.to_le_bytes(), 16);
            table.extend_from_slice(&ts.to_le_bytes());
            table.extend_from_slice(&val.to_le_bytes());
            client.send(table).await.0.unwrap();
        }
        sleep(Duration::from_millis(50)).await;

        // Send a SQLQuery and a DumpTimeRanges back-to-back on the same connection
        // with distinct request IDs and verify both succeed cleanly.
        client
            .send(
                SQLQuery("SELECT count(*) AS n FROM rocket_altitude".to_string())
                    .with_request_id(10),
            )
            .await
            .0
            .unwrap();
        client
            .send(DumpTimeRanges.with_request_id(11))
            .await
            .0
            .unwrap();

        let mut got_sql_batch = false;
        let mut got_sql_done = false;
        let mut got_ranges = false;
        while !(got_sql_done && got_ranges) {
            let pkt = client.rx.next_grow(vec![0_u8; 4096]).await.unwrap();
            match pkt {
                impeller::types::OwnedPacket::Msg(m) if m.req_id == 10 && m.id == ArrowIPC::ID => {
                    let ipc = m.parse::<ArrowIPC<'static>>().unwrap();
                    if ipc.batch.is_some() {
                        got_sql_batch = true;
                    } else {
                        got_sql_done = true;
                    }
                }
                impeller::types::OwnedPacket::Msg(m)
                    if m.req_id == 11 && m.id == DumpTimeRangesResp::ID =>
                {
                    let resp = m.parse::<DumpTimeRangesResp>().unwrap();
                    assert_eq!(resp.ranges.get(&metric_id).map(|r| r.count), Some(3));
                    got_ranges = true;
                }
                other => panic!("unexpected packet: {other:?}"),
            }
        }
        assert!(got_sql_batch);

        // Verify information_schema.tables still exposes both the table and its _stream table.
        client
            .send(
                SQLQuery(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
                        .to_string(),
                )
                .with_request_id(12),
            )
            .await
            .0
            .unwrap();
        let mut table_names = Vec::new();
        loop {
            let pkt = client.rx.next_grow(vec![0_u8; 4096]).await.unwrap();
            match pkt {
                impeller::types::OwnedPacket::Msg(m) if m.req_id == 12 && m.id == ArrowIPC::ID => {
                    let ipc = m.parse::<ArrowIPC<'static>>().unwrap();
                    let Some(bytes) = ipc.batch else {
                        break;
                    };
                    let mut decoder = arrow::ipc::reader::StreamDecoder::new();
                    let mut buf = arrow::buffer::Buffer::from(bytes.into_owned());
                    if let Some(batch) = decoder.decode(&mut buf).unwrap() {
                        use arrow::array::Array;
                        let col = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<arrow::array::StringArray>()
                            .unwrap();
                        for i in 0..col.len() {
                            table_names.push(col.value(i).to_string());
                        }
                    }
                }
                other => panic!("unexpected packet: {other:?}"),
            }
        }
        assert!(table_names.iter().any(|n| n == "rocket_altitude"));
        assert!(table_names.iter().any(|n| n == "rocket_altitude_stream"));

        // Verify SQL errors still return an ErrorResponse with matching req_id.
        client
            .send(SQLQuery("SELECT * FROM does_not_exist".to_string()).with_request_id(13))
            .await
            .0
            .unwrap();
        match client.rx.next_grow(vec![0_u8; 4096]).await.unwrap() {
            impeller::types::OwnedPacket::Msg(m) if m.req_id == 13 && m.id == ErrorResponse::ID => {
            }
            other => panic!("expected ErrorResponse for req_id 13, got {other:?}"),
        }
    }

    #[test]
    async fn test_msg_metadata_and_get_msgs() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        #[derive(postcard_schema::Schema, serde::Deserialize, serde::Serialize)]
        struct Msg {
            i: u32,
        }

        let msg_metadata = SetMsgMetadata {
            id: Msg::ID,
            metadata: MsgMetadata {
                name: "TestMessage".to_string(),
                schema: Msg::SCHEMA.into(),
                metadata: [("category".to_string(), "test".to_string())]
                    .into_iter()
                    .collect(),
            },
        };

        client.send(&msg_metadata).await.0.unwrap();
        sleep(Duration::from_millis(50)).await;

        for i in 0..5 {
            let msg = Msg { i };
            client.send(&msg).await.0.unwrap();
            sleep(Duration::from_millis(10)).await;
        }

        let get_metadata = GetMsgMetadata { msg_id: Msg::ID };
        let metadata = client.request(&get_metadata).await.unwrap();

        assert_eq!(metadata.name, "TestMessage");
        let expected_schema: OwnedNamedType = Msg::SCHEMA.into();
        assert_eq!(metadata.schema, expected_schema);
        assert_eq!(metadata.metadata.get("category").unwrap(), "test");

        let get_msgs = GetMsgs {
            msg_id: Msg::ID,
            range: Timestamp(0)..Timestamp(i64::MAX),
            limit: None,
        };

        let response = client.request(&get_msgs).await.unwrap();

        assert_eq!(response.data.len(), 5);

        for (i, (_, data)) in response.data.iter().enumerate() {
            let msg: Msg = postcard::from_bytes(data).unwrap();
            assert_eq!(msg.i, i as u32);
        }
    }

    #[test]
    async fn test_save_archive() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        // Create some test data
        let component_id = ComponentId::new("archive_test");

        // Set metadata for our test data
        client
            .send(&SetComponentMetadata::new(component_id, "TestComponent"))
            .await
            .0
            .unwrap();

        let vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(component_id)),
        )]);

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();

        // Send some data - we'll use specific values for easy verification
        let test_values = [10.5f64, 20.5, 30.5];
        for &value in &test_values {
            let mut pkt = LenPacket::table(vtable_id, 8);
            pkt.extend_aligned(&[value]);
            client.send(pkt).await.0.unwrap();
            sleep(Duration::from_millis(10)).await;
        }

        sleep(Duration::from_millis(50)).await;

        let temp_dir = std::env::temp_dir();
        let archive_path = temp_dir.join(format!("test_archive_{}", fastrand::u64(..)));

        let save_archive = SaveArchive {
            path: archive_path.clone(),
            format: ArchiveFormat::ArrowIpc,
        };

        let response = client.request(&save_archive).await.unwrap();
        assert_eq!(response.path, archive_path);
        assert!(archive_path.exists());

        let file = std::fs::File::open(archive_path.join("testcomponent.arrow")).unwrap();
        let mut reader = arrow::ipc::reader::FileReader::try_new(file, None).unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(batch.num_columns(), 2);
        assert_eq!(batch.num_rows(), 3);
        let _ = batch.column_by_name("time").unwrap();
        let component = batch.column_by_name("testcomponent").unwrap();
        let values = component
            .as_fixed_size_list()
            .values()
            .as_primitive::<Float64Type>()
            .values();
        assert_eq!(values, &[10.5, 20.5, 30.5]);
    }

    #[cfg(not(windows))]
    #[test]
    async fn test_save_archive_rejects_windows_path_on_unix() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let invalid_path = std::path::PathBuf::from("C:\\Users\\tester\\snapshot");
        if invalid_path.exists() {
            let _ = std::fs::remove_dir_all(&invalid_path);
        }

        let save_archive = SaveArchive {
            path: invalid_path.clone(),
            format: ArchiveFormat::ArrowIpc,
        };

        let err = client.request(&save_archive).await.unwrap_err();
        let description = err.to_string();
        assert!(
            description.contains("Cannot save db to"),
            "error description missing prefix: {}",
            description
        );
        assert!(
            description.contains("C:\\Users\\tester\\snapshot"),
            "error description missing path: {}",
            description
        );
        assert!(
            description.contains("Windows-style location"),
            "error description missing guidance: {}",
            description
        );
        assert!(
            !invalid_path.exists(),
            "invalid export path should not be created on unix hosts"
        );

        let invalid_drive_relative = std::path::PathBuf::from("C:Users\\tester\\snapshot2");
        let save_archive = SaveArchive {
            path: invalid_drive_relative.clone(),
            format: ArchiveFormat::ArrowIpc,
        };
        let err = client.request(&save_archive).await.unwrap_err();
        let description = err.to_string();
        assert!(
            description.contains("C:Users\\tester\\snapshot2"),
            "error description missing drive-relative path: {}",
            description
        );
    }

    #[test]
    async fn test_error_handling_invalid_query() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let invalid_sql = "SELECT * FROM nonexistent_table";
        let mut sub = client
            .stream(&SQLQuery(invalid_sql.to_string()))
            .await
            .unwrap();
        sub.next().await.expect_err("sql query didnt return err");
    }

    #[test]
    async fn test_get_time_series_empty_and_not_found() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("test_component");

        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable: vtable([raw_field(
                    0,
                    4,
                    schema(PrimType::F32, &[], component(component_id)),
                )]),
            })
            .await
            .0
            .unwrap();

        let query = GetTimeSeries {
            id: 1u16.to_le_bytes(),
            range: Timestamp(0)..Timestamp(10000),
            component_id,
            limit: None,
        };

        let result = client.request(&query).await.unwrap();
        assert!(result.timestamps().unwrap().is_empty());
        assert!(result.data().unwrap().is_empty());

        // Now try with non-existent component
        let non_existent_component_id = ComponentId::new("non_existent_component");

        let query = GetTimeSeries {
            id: 1u16.to_le_bytes(),
            range: Timestamp(0)..Timestamp(10000),
            component_id: non_existent_component_id,
            limit: None,
        };

        // Should return an error for non-existent component
        let result = client.request(&query).await;
        assert!(
            result.is_err(),
            "Request for non-existent component should fail"
        );
    }

    #[test]
    async fn test_get_schema_not_found() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let non_existent_component_id = ComponentId::new("non_existent_component");

        let get_schema = GetSchema {
            component_id: non_existent_component_id,
        };

        let result = client.request(&get_schema).await;
        let Err(impeller_stellar::Error::Response(resp)) = result else {
            panic!("invalid error");
        };
        assert_eq!(
            elodin_db::Error::ComponentNotFound(non_existent_component_id).to_string(),
            resp.description
        );
    }

    #[test]
    async fn test_get_component_metadata_not_found() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        // Try to get metadata for a non-existent component
        let non_existent_component_id = ComponentId::new("non_existent_component");

        let get_metadata = GetComponentMetadata {
            component_id: non_existent_component_id,
        };

        let result = client.request(&get_metadata).await.unwrap_err();
        let impeller_stellar::Error::Response(resp) = result else {
            panic!("invalid error");
        };
        assert_eq!(
            elodin_db::Error::ComponentNotFound(non_existent_component_id).to_string(),
            resp.description
        );
    }

    #[test]
    async fn test_get_msg_metadata_not_found() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let msg_id = 9999u16.to_le_bytes();

        let get_metadata = GetMsgMetadata { msg_id };

        let result = client.request(&get_metadata).await.unwrap_err();
        let impeller_stellar::Error::Response(resp) = result else {
            panic!("invalid error");
        };
        assert_eq!(
            elodin_db::Error::MsgNotFound(msg_id).to_string(),
            resp.description
        );
    }

    #[test]
    async fn test_get_msgs_not_found() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        // Try to get messages for a non-existent message ID
        let msg_id = 9999u16.to_le_bytes();

        let get_msgs = GetMsgs {
            msg_id,
            range: Timestamp(0)..Timestamp(i64::MAX),
            limit: None,
        };

        let result = client.request(&get_msgs).await.unwrap_err();
        let impeller_stellar::Error::Response(resp) = result else {
            panic!("invalid error");
        };
        assert_eq!(resp.description, format!("msg not found {:?}", msg_id));
    }

    #[test]
    async fn test_concurrent_clients() {
        let (addr, _db) = setup_test_db().await.unwrap();

        let component_id = ComponentId::new("concurrent_test");

        // Define a vtable that will be used by all clients
        // No explicit timestamp - let server auto-assign to avoid time-travel errors
        let vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[1], component(component_id)),
        )]);
        let vtable_id = 1u16.to_le_bytes();

        // Set up the vtable and metadata
        let mut setup_client = Client::connect(addr).await.unwrap();
        setup_client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();
        setup_client
            .send(&SetComponentMetadata::new(
                component_id,
                "Concurrent Test Component",
            ))
            .await
            .0
            .unwrap();

        flush(&mut setup_client).await;

        const NUM_CLIENTS: usize = 5;
        const WRITES_PER_CLIENT: usize = 10;

        let mut join_handles = Vec::with_capacity(NUM_CLIENTS);

        for client_id in 0..NUM_CLIENTS {
            let client_addr = addr;
            let client_vtable_id = vtable_id;

            join_handles.push(spawn(async move {
                let mut client = Client::connect(client_addr).await.unwrap();
                let base_value = (client_id * 100) as f64;

                for i in 0..WRITES_PER_CLIENT {
                    let value = base_value + i as f64;
                    let mut pkt = LenPacket::table(client_vtable_id, 8);
                    pkt.extend_aligned(&[value]);
                    client.send(pkt).await.0.unwrap();
                    // Longer sleep between writes to reduce timestamp collisions
                    sleep(Duration::from_millis(10)).await;
                }

                client_id
            }));
        }

        for handle in join_handles {
            let _ = handle.await;
        }

        // Poll the database until we get the expected count (with timeout)
        // Note: With concurrent clients and auto-assigned timestamps, we might
        // occasionally lose a packet to time-travel errors, so we accept >= 95% success
        let mut verification_client = Client::connect(addr).await.unwrap();

        let expected_count = NUM_CLIENTS * WRITES_PER_CLIENT;
        let min_acceptable = (expected_count * 95) / 100; // Accept 95% success rate
        let timeout = Duration::from_secs(10);
        let start = std::time::Instant::now();

        let actual_count = loop {
            let query = GetTimeSeries {
                id: vtable_id,
                range: Timestamp(0)..Timestamp(i64::MAX),
                component_id,
                limit: Some(expected_count),
            };

            let time_series = verification_client.request(&query).await.unwrap();
            let data = <[f64]>::ref_from_bytes(time_series.data().unwrap()).unwrap();
            let count = data.len();

            // Accept if we have at least the minimum acceptable count
            if count >= min_acceptable {
                break count;
            }

            if start.elapsed() > timeout {
                panic!(
                    "Timeout waiting for data: expected {}, got {} (min acceptable: {}) after {:?}",
                    expected_count,
                    count,
                    min_acceptable,
                    start.elapsed()
                );
            }

            sleep(Duration::from_millis(10)).await;
        };

        // Verify we got at least 95% of expected packets
        assert!(
            actual_count >= min_acceptable,
            "Expected at least {} packets (95% of {}), got {}",
            min_acceptable,
            expected_count,
            actual_count
        );
    }

    #[test]
    async fn test_database_restart() {
        let temp_dir =
            std::env::temp_dir().join(format!("elodin_db_restart_test_{}", fastrand::u64(..)));
        let vtable_id = 1u16.to_le_bytes();
        let test_value = 42.0;
        let component_id = ComponentId::new("restart_test");

        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();

            let server = Server::from_listener(listener, temp_dir.clone()).unwrap();

            stellar(move || async { server.run().await });

            let mut client = Client::connect(addr).await.unwrap();

            client
                .send(&SetComponentMetadata::new(
                    component_id,
                    "Restart Test Component",
                ))
                .await
                .0
                .unwrap();

            let vtable = vtable([raw_field(
                0,
                8,
                schema(PrimType::F64, &[1], component(component_id)),
            )]);
            client
                .send(&VTableMsg {
                    id: vtable_id,
                    vtable,
                })
                .await
                .0
                .unwrap();

            let mut pkt = LenPacket::table(vtable_id, 8);
            pkt.extend_aligned(&[test_value]);
            client.send(pkt).await.0.unwrap();

            sleep(Duration::from_millis(100)).await;

            let query = GetTimeSeries {
                id: vtable_id,
                range: Timestamp(0)..Timestamp(i64::MAX),
                component_id,
                limit: Some(256),
            };
            let time_series = client.request(&query).await.unwrap();
            let data_before = <[f64]>::ref_from_bytes(time_series.data().unwrap()).unwrap();
            assert_eq!(data_before, &[test_value]);
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let new_addr = listener.local_addr().unwrap();

        let new_server = Server::from_listener(listener, temp_dir.clone()).unwrap();

        stellar(move || async { new_server.run().await });

        let mut new_client = Client::connect(new_addr).await.unwrap();
        sleep(Duration::from_millis(100)).await;

        let component_metadata = new_client
            .request(&GetComponentMetadata { component_id })
            .await
            .unwrap();
        assert_eq!(component_metadata.name, "Restart Test Component");

        let get_schema = GetSchema { component_id };
        let SchemaMsg(schema) = new_client.request(&get_schema).await.unwrap();
        assert_eq!(schema.prim_type(), PrimType::F64);
        assert_eq!(schema.shape(), &[1]);

        let query = GetTimeSeries {
            id: vtable_id,
            range: Timestamp(0)..Timestamp(i64::MAX),
            component_id,
            limit: Some(256),
        };
        let new_time_series = new_client.request(&query).await.unwrap();
        let data_after = <[f64]>::ref_from_bytes(new_time_series.data().unwrap()).unwrap();
        assert_eq!(data_after, &[test_value]);

        if temp_dir.exists() {
            let _ = std::fs::remove_dir_all(&temp_dir);
        }
    }

    #[test]
    async fn test_large_dataset_performance() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("large_dataset");

        let vtable = vtable([raw_field(
            0,
            800,
            schema(PrimType::F64, &[100], component(component_id)),
        )]);

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();
        client
            .send(&SetComponentMetadata::new(component_id, "Large Dataset"))
            .await
            .0
            .unwrap();

        for packet_num in 0..20 {
            let mut values = Vec::with_capacity(100);
            for i in 0..100 {
                values.push((packet_num * 100 + i) as f64);
            }

            let mut pkt = LenPacket::table(vtable_id, 800);
            pkt.extend_aligned(&values);
            client.send(pkt).await.0.unwrap();

            if packet_num % 5 == 0 {
                sleep(Duration::from_millis(10)).await;
            }
        }

        sleep(Duration::from_millis(100)).await;

        let query_limited = GetTimeSeries {
            id: vtable_id,
            range: Timestamp(0)..Timestamp(i64::MAX),
            component_id,
            limit: Some(10),
        };

        let time_series_limited = client.request(&query_limited).await.unwrap();
        assert!(time_series_limited.timestamps().unwrap().len() <= 10);

        let query_all = GetTimeSeries {
            id: vtable_id,
            range: Timestamp(0)..Timestamp(i64::MAX),
            component_id,
            limit: None,
        };

        let time_series_all = client.request(&query_all).await.unwrap();

        assert!(!time_series_all.timestamps().unwrap().is_empty());

        let data_flat = time_series_all.data().unwrap();
        assert_eq!(data_flat.len() % (100 * 8), 0);
    }

    #[test]
    async fn test_complex_query() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        client
            .send(&SetComponentMetadata::new("sensor1.temp", "sensor1.temp"))
            .await
            .0
            .unwrap();

        client
            .send(&SetComponentMetadata::new("sensor2.temp", "sensor2.temp"))
            .await
            .0
            .unwrap();

        // Create vtables for both entities
        let vtable1 = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[], component("sensor1.temp")),
        )]);

        let vtable2 = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[], component("sensor2.temp")),
        )]);

        let vtable_id1 = 1u16.to_le_bytes();
        let vtable_id2 = 2u16.to_le_bytes();

        client
            .send(&VTableMsg {
                id: vtable_id1,
                vtable: vtable1,
            })
            .await
            .0
            .unwrap();

        client
            .send(&VTableMsg {
                id: vtable_id2,
                vtable: vtable2,
            })
            .await
            .0
            .unwrap();

        for i in 0..5 {
            let value = 20.0 + i as f64 * 1.5;
            let mut pkt = LenPacket::table(vtable_id1, 8);
            pkt.extend_aligned(&[value]);
            client.send(pkt).await.0.unwrap();
        }

        for i in 0..5 {
            let value = 15.0 + i as f64 * 0.5;
            let mut pkt = LenPacket::table(vtable_id2, 8);
            pkt.extend_aligned(&[value]);
            client.send(pkt).await.0.unwrap();
            sleep(Duration::from_millis(10)).await;
        }

        sleep(Duration::from_millis(100)).await;

        let sql = "SELECT * FROM `sensor_1_temp`, `sensor_2_temp` WHERE `sensor_1_temp`.`sensor_1_temp` > 22.0";
        let mut stream = client.stream(&SQLQuery(sql.to_string())).await.unwrap();

        let mut batches = vec![];
        loop {
            let msg = stream.next().await.unwrap();
            let Some(batch) = msg.batch else {
                break;
            };
            let mut decoder = arrow::ipc::reader::StreamDecoder::new();
            let mut buffer = arrow::buffer::Buffer::from(batch.into_owned());
            if let Some(batch) = decoder.decode(&mut buffer).unwrap() {
                batches.push(batch);
            }
        }

        let sql_simple = "SELECT * FROM `sensor_1_temp` UNION ALL SELECT * FROM `sensor_2_temp`";
        let mut stream_simple = client
            .stream(&SQLQuery(sql_simple.to_string()))
            .await
            .unwrap();

        let mut all_data = vec![];
        loop {
            let msg = stream_simple.next().await.unwrap();
            let Some(batch) = msg.batch else {
                break;
            };
            let mut decoder = arrow::ipc::reader::StreamDecoder::new();
            let mut buffer = arrow::buffer::Buffer::from(batch.into_owned());
            if let Some(batch) = decoder.decode(&mut buffer).unwrap() {
                all_data.push(batch);
            }
        }

        assert!(!all_data.is_empty());
    }

    #[test]
    async fn test_subscribe_last_updated() {
        let (addr, db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();
        let mut sub_client = Client::connect(addr).await.unwrap();

        // we subscribe first to ensure we dont miss any last updates
        let mut stream = sub_client.stream(&SubscribeLastUpdated).await.unwrap();

        let component_id = ComponentId::new("test_component");

        let vtable = vtable([raw_field(
            0,
            8,
            schema(PrimType::F64, &[], component(component_id)),
        )]);

        let vtable_id = 1u16.to_le_bytes();
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable,
            })
            .await
            .0
            .unwrap();

        let last_updated = stream.next().await.unwrap();
        let correct_last_updated = db.last_updated.latest();
        assert_eq!(correct_last_updated, last_updated.0);

        let value = 42.0f64;
        let mut pkt = LenPacket::table(vtable_id, 8);
        pkt.extend_aligned(&[value]);
        client.send(pkt).await.0.unwrap();

        let last_updated = stream.next().await.unwrap();
        let correct_last_updated = db.last_updated.latest();
        assert_eq!(correct_last_updated, last_updated.0);
    }

    #[test]
    async fn test_invalid_table_schema() {
        let (addr, _) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("test_component");
        {
            let vtable = vtable([raw_field(
                0,
                8,
                schema(PrimType::F64, &[1], component(component_id)),
            )]);

            client
                .send(&VTableMsg {
                    id: 1u16.to_le_bytes(),
                    vtable,
                })
                .await
                .0
                .unwrap();

            let mut pkt = LenPacket::table(1u16.to_le_bytes(), 8);
            pkt.extend_aligned(&[42.0f64]);
            client.send(pkt).await.0.unwrap();
        }

        sleep(Duration::from_millis(10)).await;

        let vtable_different_type = vtable([raw_field(
            0,
            4,
            schema(PrimType::F32, &[1], component(component_id)),
        )]);

        let vtable_id = 2u16.to_le_bytes();
        client
            .send(
                VTableMsg {
                    id: vtable_id,
                    vtable: vtable_different_type,
                }
                .with_request_id(42),
            )
            .await
            .0
            .unwrap();

        let Err(impeller_stellar::Error::Response(err)) = client.recv::<()>(42).await else {
            panic!("invalid response");
        };
        assert_eq!(
            elodin_db::Error::SchemaMismatch.to_string(),
            err.description
        );
    }

    #[test]
    async fn test_time_travel() {
        let (addr, _db) = setup_test_db().await.unwrap();
        let mut client = Client::connect(addr).await.unwrap();

        let component_id = ComponentId::new("time_travel_test");
        let vtable = vtable([raw_field(
            0,
            8,
            timestamp(
                raw_table(8, 8),
                schema(PrimType::F64, &[1], component(component_id)),
            ),
        )]);

        client
            .send(&VTableMsg {
                id: 1u16.to_le_bytes(),
                vtable,
            })
            .await
            .0
            .unwrap();

        let mut pkt = LenPacket::table(1u16.to_le_bytes(), 8);
        pkt.extend_aligned(&[42.0f64]);
        pkt.push_aligned(Timestamp(100));
        client.send(pkt).await.0.unwrap();

        let mut pkt = LenPacket::table(1u16.to_le_bytes(), 8);
        pkt.extend_aligned(&[40.0f64]);
        pkt.push_aligned(Timestamp(1));
        client.send(pkt.with_request_id(42)).await.0.unwrap();
        sleep(Duration::from_millis(10)).await;

        let Err(impeller_stellar::Error::Response(err)) = client.recv::<()>(42).await else {
            panic!("invalid response");
        };
        assert_eq!(elodin_db::Error::TimeTravel.to_string(), err.description);
    }

    // ── Follow-mode tests ──────────────────────────────────────────────

    /// Spin up a source DB and a follower DB connected to it.
    /// Returns (source_addr, source_db, follower_addr, follower_db).
    async fn setup_follow_pair(
        packet_size: usize,
    ) -> Result<(SocketAddr, Arc<DB>, SocketAddr, Arc<DB>), Error> {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        // Source server
        let src_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_addr = src_listener.local_addr().unwrap();
        let src_temp =
            std::env::temp_dir().join(format!("elodin_db_follow_src_{}", fastrand::u64(..)));
        if src_temp.exists() {
            let _ = std::fs::remove_dir_all(&src_temp);
        }
        let src_server = Server::from_listener(src_listener, src_temp)?;
        let src_db = src_server.db.clone();
        stellar(move || async { src_server.run().await });

        // Follower server
        let fol_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let fol_addr = fol_listener.local_addr().unwrap();
        let fol_temp =
            std::env::temp_dir().join(format!("elodin_db_follow_fol_{}", fastrand::u64(..)));
        if fol_temp.exists() {
            let _ = std::fs::remove_dir_all(&fol_temp);
        }
        let fol_server = Server::from_listener(fol_listener, fol_temp)?;
        let fol_db = fol_server.db.clone();
        stellar(move || async { fol_server.run().await });

        // Spawn follower task
        let follow_db = fol_db.clone();
        stellar(move || {
            elodin_db::follow::run_follower(
                elodin_db::follow::FollowConfig {
                    source_addr: src_addr,
                    target_packet_size: packet_size,
                    reconnect_delay: Duration::from_millis(100),
                },
                follow_db,
            )
        });

        // Give the follower time to connect and perform initial sync
        sleep(Duration::from_millis(500)).await;

        Ok((src_addr, src_db, fol_addr, fol_db))
    }

    #[test]
    async fn test_follow_equal_timestamps_in_backfill_and_later_iterations() {
        let (_, source, _, follower) = setup_follow_pair(1500).await.unwrap();
        let id = impeller::types::msg_id("equal_follow_timestamps");
        source.push_msg(Timestamp(100), id, b"A").unwrap();
        source.push_msg(Timestamp(100), id, b"B").unwrap();
        assert!(wait_for_msg_count(&follower, id, 2, Duration::from_secs(5)).await);
        // Arrival after the source has advanced its cursor, including identical bytes.
        source.push_msg(Timestamp(100), id, b"B").unwrap();
        assert!(wait_for_msg_count(&follower, id, 3, Duration::from_secs(5)).await);
        follower.with_state_mut(|state| {
            let log = state.get_or_insert_msg_log(id, &follower.path).unwrap();
            assert_eq!(log.timestamps(), &[Timestamp(100); 3]);
            assert_eq!(log.get_index(0).unwrap().1.as_ref(), b"A");
            assert_eq!(log.get_index(1).unwrap().1.as_ref(), b"B");
            assert_eq!(log.get_index(2).unwrap().1.as_ref(), b"B");
        });
    }

    #[test]
    async fn test_follow_legacy_request_remains_timestamped() {
        let (address, source) = setup_test_db().await.unwrap();
        let id = impeller::types::msg_id("legacy_follow");
        source.push_msg(Timestamp(100), id, b"A").unwrap();
        source.push_msg(Timestamp(100), id, b"B").unwrap();
        let mut client = Client::connect(address).await.unwrap();
        client
            .send(&FollowStream {
                target_packet_size: 1500,
            })
            .await
            .0
            .unwrap();
        for expected in [b"A", b"B"] {
            let packet = futures_lite::future::race(client.rx.next_grow(vec![0; 128]), async {
                sleep(Duration::from_secs(5)).await;
                panic!("legacy follow request did not stream messages");
            })
            .await
            .unwrap();
            let impeller::types::OwnedPacket::Msg(message) = packet else {
                panic!("expected a legacy timestamped message");
            };
            assert_eq!(message.id, id);
            assert_eq!(message.timestamp, Some(Timestamp(100)));
            assert_eq!(&*message.buf, expected);
        }
    }

    #[test]
    async fn test_follow_reopen_equal_occurrences_and_source_truncation() {
        use stellarator::{
            struc_con::{Joinable, ThreadBuilder},
            util::CancelToken,
        };
        let (address, source) = setup_test_db().await.unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("follower");
        let follower = Arc::new(DB::create(path.clone()).unwrap());
        let id = impeller::types::msg_id("repeated_occurrences");
        for _ in 0..600 {
            source.push_msg(Timestamp(100), id, b"same").unwrap();
        }
        let start = |db: Arc<DB>, cancel: CancelToken| {
            ThreadBuilder::default()
                .cancel_token(cancel)
                .stellar(move || {
                    elodin_db::follow::run_follower(
                        elodin_db::follow::FollowConfig {
                            source_addr: address,
                            reconnect_delay: Duration::from_millis(100),
                            ..Default::default()
                        },
                        db,
                    )
                })
        };
        let cancel = CancelToken::default();
        let task = start(follower.clone(), cancel.clone());
        assert!(wait_for_msg_count(&follower, id, 600, Duration::from_secs(5)).await);
        cancel.cancel();
        assert!(task.join().await.unwrap().is_none());
        follower.flush_all().unwrap();
        drop(follower);

        source.push_msg(Timestamp(100), id, b"same").unwrap();
        source.push_msg(Timestamp(100), id, b"different").unwrap();
        let follower = Arc::new(DB::open(path).unwrap());
        let task = start(follower.clone(), CancelToken::default());
        assert!(wait_for_msg_count(&follower, id, 602, Duration::from_secs(5)).await);
        follower.with_state_mut(|state| {
            let log = state.get_or_insert_msg_log(id, &follower.path).unwrap();
            assert_eq!(log.timestamps(), &[Timestamp(100); 602]);
            for index in 0..601 {
                assert_eq!(log.get_index(index).unwrap().1.as_ref(), b"same");
            }
            assert_eq!(log.get_index(601).unwrap().1.as_ref(), b"different");
        });

        // An identical prefix after truncation is a different source history.
        source.truncate_msg_log(id).unwrap();
        for _ in 0..602 {
            source.push_msg(Timestamp(100), id, b"same").unwrap();
        }
        let result = futures_lite::future::race(task.join(), async {
            sleep(Duration::from_secs(5)).await;
            panic!("follower did not report the truncated source");
        })
        .await
        .unwrap();
        assert!(
            matches!(result, Some(Err(Error::FollowHistoryChanged { id: found })) if found == id)
        );
        assert_eq!(
            follower.with_state_mut(|s| s
                .get_or_insert_msg_log(id, &follower.path)
                .unwrap()
                .timestamps()
                .len()),
            602
        );
    }

    #[test]
    async fn test_follow_large_message_and_subsequent_message() {
        let (_, source, _, follower) = setup_follow_pair(1500).await.unwrap();
        let id = impeller::types::msg_id("large_follow_message");
        let payload = vec![0xa5; 32 * 1024 * 1024];
        source.push_msg(Timestamp(100), id, &payload).unwrap();
        source
            .push_msg(Timestamp(101), id, b"after large frame")
            .unwrap();
        assert!(wait_for_msg_count(&follower, id, 2, Duration::from_secs(30)).await);
        follower.with_state_mut(|state| {
            let log = state.get_or_insert_msg_log(id, &follower.path).unwrap();
            assert!(
                log.get_index(0).unwrap().1.as_ref() == payload.as_slice(),
                "large replicated payload differs from the source"
            );
            assert_eq!(log.get_index(1).unwrap().1.as_ref(), b"after large frame");
        });
    }

    /// Helper: register a VTable and send typed component samples over an
    /// existing client connection.  No per-sample sleeps -- only a short
    /// delay after VTable registration.
    #[allow(clippy::too_many_arguments)]
    async fn send_timestamped_samples(
        client: &mut Client,
        component_id: ComponentId,
        component_name: &str,
        vtable_id: [u8; 2],
        prim: PrimType,
        shape: &[u64],
        timestamps: &[Timestamp],
        make_row: impl Fn(usize) -> Vec<u8>,
    ) {
        client
            .send(&SetComponentMetadata::new(component_id, component_name))
            .await
            .0
            .unwrap();

        let elem_count: usize = shape.iter().product::<u64>().max(1) as usize;
        let prim_size = match prim {
            PrimType::F64 | PrimType::U64 | PrimType::I64 => 8,
            PrimType::F32 | PrimType::U32 | PrimType::I32 => 4,
            PrimType::U16 | PrimType::I16 => 2,
            PrimType::U8 | PrimType::I8 | PrimType::Bool => 1,
        };
        let row_size = elem_count * prim_size;

        let vt = vtable([raw_field(
            0,
            row_size as u16,
            timestamp(
                raw_table(row_size as u16, 8),
                schema(prim, shape, component(component_id)),
            ),
        )]);
        client
            .send(&VTableMsg {
                id: vtable_id,
                vtable: vt,
            })
            .await
            .0
            .unwrap();
        sleep(Duration::from_millis(50)).await;

        for (i, ts) in timestamps.iter().enumerate() {
            let row = make_row(i);
            let mut pkt = LenPacket::table(vtable_id, row.len() + 8);
            pkt.extend_from_slice(&row);
            pkt.extend_aligned(&[ts.0]);
            client.send(pkt).await.0.unwrap();
        }
    }

    /// Convenience wrapper for scalar f64 components.
    async fn send_f64_samples(
        client: &mut Client,
        component_id: ComponentId,
        name: &str,
        vtable_id: [u8; 2],
        samples: &[(Timestamp, f64)],
    ) {
        let timestamps: Vec<Timestamp> = samples.iter().map(|(ts, _)| *ts).collect();
        let values: Vec<f64> = samples.iter().map(|(_, v)| *v).collect();
        send_timestamped_samples(
            client,
            component_id,
            name,
            vtable_id,
            PrimType::F64,
            &[],
            &timestamps,
            |i| values[i].to_le_bytes().to_vec(),
        )
        .await;
    }

    /// Helper: poll until a component has at least `min_count` samples
    /// in the given DB, with a timeout.
    async fn wait_for_component_samples(
        db: &Arc<DB>,
        component_id: ComponentId,
        min_count: usize,
        timeout: Duration,
    ) -> bool {
        let start = Instant::now();
        loop {
            let count = db.with_state(|state| {
                state
                    .get_component(component_id)
                    .and_then(|c| {
                        c.time_series
                            .get_range(&(Timestamp(i64::MIN)..Timestamp(i64::MAX)))
                            .map(|(ts, _)| ts.len())
                    })
                    .unwrap_or(0)
            });
            if count >= min_count {
                return true;
            }
            if start.elapsed() > timeout {
                return false;
            }
            sleep(Duration::from_millis(50)).await;
        }
    }

    /// Helper: poll until a message log has at least `min_count` messages.
    async fn wait_for_msg_count(
        db: &Arc<DB>,
        msg_id: impeller::types::PacketId,
        min_count: usize,
        timeout: Duration,
    ) -> bool {
        let start = Instant::now();
        let db_path = db.path.clone();
        loop {
            let count = db.with_state_mut(|state| {
                state
                    .get_or_insert_msg_log(msg_id, &db_path)
                    .map(|log| log.timestamps().len())
                    .unwrap_or(0)
            });
            if count >= min_count {
                return true;
            }
            if start.elapsed() > timeout {
                return false;
            }
            sleep(Duration::from_millis(50)).await;
        }
    }

    // ── DB comparison helpers ────────────────────────────────────────────

    /// Read all .csv files in a directory, returning filename -> contents.
    fn collect_csv_files(dir: &Path) -> BTreeMap<String, String> {
        let mut files = BTreeMap::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "csv") {
                    let name = path.file_name().unwrap().to_string_lossy().to_string();
                    let content = std::fs::read_to_string(&path).unwrap();
                    files.insert(name, content);
                }
            }
        }
        files
    }

    /// Export both databases to CSV and assert they produce identical files.
    fn assert_exports_match(src_db: &Arc<DB>, fol_db: &Arc<DB>, pattern: Option<&str>) {
        let src_out = std::env::temp_dir().join(format!("elodin_export_src_{}", fastrand::u64(..)));
        let fol_out = std::env::temp_dir().join(format!("elodin_export_fol_{}", fastrand::u64(..)));

        src_db.flush_all().unwrap();
        fol_db.flush_all().unwrap();

        let opts = |pat: Option<&str>| elodin_db::export::ExportOptions {
            flatten: true,
            pattern: pat.map(String::from),
            csv_fast_floats: false,
            join: false,
            ..Default::default()
        };

        elodin_db::export::run(
            src_db.path.clone(),
            src_out.clone(),
            elodin_db::export::ExportFormat::Csv,
            opts(pattern),
        )
        .unwrap();

        elodin_db::export::run(
            fol_db.path.clone(),
            fol_out.clone(),
            elodin_db::export::ExportFormat::Csv,
            opts(pattern),
        )
        .unwrap();

        let src_files = collect_csv_files(&src_out);
        let fol_files = collect_csv_files(&fol_out);

        assert_eq!(
            src_files.keys().collect::<BTreeSet<_>>(),
            fol_files.keys().collect::<BTreeSet<_>>(),
            "source and follower should have the same set of exported CSV files"
        );

        for (name, src_content) in &src_files {
            let fol_content = &fol_files[name];
            assert_eq!(
                src_content, fol_content,
                "CSV mismatch for {}: source and follower data differ",
                name
            );
        }

        let _ = std::fs::remove_dir_all(&src_out);
        let _ = std::fs::remove_dir_all(&fol_out);
    }

    /// Read the committed data from an AppendLog file on disk.
    /// Returns bytes 16..committed_len -- the `extra` field (start_timestamp
    /// for index, element_size for data) plus all committed data.  Bytes
    /// 0-15 (committed_len + head_len atomics) are runtime bookkeeping and
    /// skipped.  The `extra` field IS included because the follower now
    /// sets it to match the source's value during backfill.
    fn read_append_log_committed(path: &Path) -> Vec<u8> {
        let Ok(mut file) = std::fs::File::open(path) else {
            return vec![];
        };
        let file_len = file.metadata().map_or(0, |m| m.len());
        let mut header = [0u8; 16];
        if file.read_exact(&mut header).is_err() {
            return vec![];
        }
        let committed_len = u64::from_ne_bytes(header[0..8].try_into().unwrap());
        if committed_len <= 16 || committed_len > file_len {
            return vec![];
        }
        let mut data = Vec::new();
        file.take(committed_len - 16)
            .read_to_end(&mut data)
            .unwrap();
        data
    }

    /// Compare the data-bearing files in two DB directories.
    /// Skips db_state (contains creation timestamps). For AppendLog files,
    /// compares only the deterministic portion (bytes 16..committed_len).
    fn assert_db_files_match(src_path: &Path, fol_path: &Path) {
        // Collect numeric component directories from source.
        let src_entries: BTreeSet<String> = std::fs::read_dir(src_path)
            .unwrap()
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                e.path().is_dir() && name != "msgs" && name.chars().all(|c| c.is_ascii_digit())
            })
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();

        let fol_entries: BTreeSet<String> = std::fs::read_dir(fol_path)
            .unwrap()
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                e.path().is_dir() && name != "msgs" && name.chars().all(|c| c.is_ascii_digit())
            })
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();

        assert_eq!(
            src_entries, fol_entries,
            "source and follower should have the same component directories"
        );

        // Compare each component directory.
        for comp_id in &src_entries {
            let src_dir = src_path.join(comp_id);
            let fol_dir = fol_path.join(comp_id);

            // schema: byte-for-byte
            let src_schema = src_dir.join("schema");
            let fol_schema = fol_dir.join("schema");
            if src_schema.exists() {
                assert!(
                    fol_schema.exists(),
                    "follower missing schema for component {}",
                    comp_id
                );
                assert_eq!(
                    std::fs::read(&src_schema).unwrap(),
                    std::fs::read(&fol_schema).unwrap(),
                    "schema mismatch for component {}",
                    comp_id
                );
            }

            // metadata: byte-for-byte (if present in source)
            let src_meta = src_dir.join("metadata");
            let fol_meta = fol_dir.join("metadata");
            if src_meta.exists() {
                assert!(
                    fol_meta.exists(),
                    "follower missing metadata for component {}",
                    comp_id
                );
                assert_eq!(
                    std::fs::read(&src_meta).unwrap(),
                    std::fs::read(&fol_meta).unwrap(),
                    "metadata mismatch for component {}",
                    comp_id
                );
            }

            // index and data: compare committed portions of AppendLog files
            for filename in &["index", "data"] {
                let src_file = src_dir.join(filename);
                let fol_file = fol_dir.join(filename);
                if src_file.exists() {
                    assert!(
                        fol_file.exists(),
                        "follower missing {} for component {}",
                        filename,
                        comp_id
                    );
                    let src_data = read_append_log_committed(&src_file);
                    let fol_data = read_append_log_committed(&fol_file);
                    assert_eq!(
                        src_data,
                        fol_data,
                        "{} data mismatch for component {} (src {} bytes, fol {} bytes)",
                        filename,
                        comp_id,
                        src_data.len(),
                        fol_data.len()
                    );
                }
            }
        }

        // Compare msgs/ subdirectories.
        let src_msgs = src_path.join("msgs");
        let fol_msgs = fol_path.join("msgs");
        if src_msgs.exists() {
            let src_msg_ids: BTreeSet<String> = std::fs::read_dir(&src_msgs)
                .unwrap()
                .flatten()
                .filter(|e| e.path().is_dir())
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();

            let fol_msg_ids: BTreeSet<String> = if fol_msgs.exists() {
                std::fs::read_dir(&fol_msgs)
                    .unwrap()
                    .flatten()
                    .filter(|e| e.path().is_dir())
                    .map(|e| e.file_name().to_string_lossy().to_string())
                    .collect()
            } else {
                BTreeSet::new()
            };

            assert_eq!(
                src_msg_ids, fol_msg_ids,
                "source and follower should have the same message log directories"
            );

            for msg_id in &src_msg_ids {
                let src_msg_dir = src_msgs.join(msg_id);
                let fol_msg_dir = fol_msgs.join(msg_id);

                for filename in &["timestamps", "offsets", "data_log"] {
                    let src_file = src_msg_dir.join(filename);
                    let fol_file = fol_msg_dir.join(filename);
                    if src_file.exists() {
                        assert!(
                            fol_file.exists(),
                            "follower missing msgs/{}/{}",
                            msg_id,
                            filename
                        );
                        let src_data = read_append_log_committed(&src_file);
                        let fol_data = read_append_log_committed(&fol_file);
                        assert_eq!(
                            src_data,
                            fol_data,
                            "msgs/{}/{} data mismatch (src {} bytes, fol {} bytes)",
                            msg_id,
                            filename,
                            src_data.len(),
                            fol_data.len()
                        );
                    }
                }

                // metadata: byte-for-byte
                let src_meta = src_msg_dir.join("metadata");
                let fol_meta = fol_msg_dir.join("metadata");
                if src_meta.exists() {
                    assert!(
                        fol_meta.exists(),
                        "follower missing msgs/{}/metadata",
                        msg_id
                    );
                    assert_eq!(
                        std::fs::read(&src_meta).unwrap(),
                        std::fs::read(&fol_meta).unwrap(),
                        "msgs/{}/metadata mismatch",
                        msg_id
                    );
                }
            }
        }
    }

    /// Covers: metadata sync, component backfill + real-time, message
    /// backfill + real-time, microsecond timestamp preservation,
    /// backfill/real-time boundary, CSV + binary comparison.
    #[test]
    async fn test_follow_basic_replication() {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        // Start source.
        let src_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_addr = src_listener.local_addr().unwrap();
        let src_temp =
            std::env::temp_dir().join(format!("elodin_db_follow_basic_{}", fastrand::u64(..)));
        if src_temp.exists() {
            let _ = std::fs::remove_dir_all(&src_temp);
        }
        let src_server = Server::from_listener(src_listener, src_temp).unwrap();
        let src_db = src_server.db.clone();
        stellar(move || async { src_server.run().await });

        let component_id = ComponentId::new("follow_sensor");
        let vtable_id = 10u16.to_le_bytes();
        let msg_name = "follow_telemetry";
        let msg_id = impeller::types::msg_id(msg_name);

        // Pre-connect: write 3 component samples with realistic timestamps.
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            send_f64_samples(
                &mut client,
                component_id,
                "Follow Sensor",
                vtable_id,
                &[
                    (Timestamp(1_700_000_000_000_000), 10.0),
                    (Timestamp(1_700_000_000_100_000), 20.0),
                    (Timestamp(1_700_000_000_200_000), 30.0),
                ],
            )
            .await;

            // Pre-connect: write 2 messages.
            client
                .send(&SetMsgMetadata {
                    id: msg_id,
                    metadata: MsgMetadata {
                        name: msg_name.to_string(),
                        schema: <impeller_wkt::OpaqueBytes as postcard_schema::Schema>::SCHEMA
                            .into(),
                        metadata: Default::default(),
                    },
                })
                .await
                .0
                .unwrap();
            sleep(Duration::from_millis(50)).await;

            for i in 0..2u32 {
                let ts = Timestamp(1_700_000_000_050_000 + i as i64 * 100_000);
                let payload = i.to_le_bytes();
                let mut pkt = LenPacket::msg_with_timestamp(msg_id, ts, payload.len());
                pkt.extend_from_slice(&payload);
                client.send(pkt).await.0.unwrap();
            }
        }
        sleep(Duration::from_millis(100)).await;

        // Start follower.
        let fol_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _fol_addr = fol_listener.local_addr().unwrap();
        let fol_temp =
            std::env::temp_dir().join(format!("elodin_db_follow_basic_fol_{}", fastrand::u64(..)));
        if fol_temp.exists() {
            let _ = std::fs::remove_dir_all(&fol_temp);
        }
        let fol_server = Server::from_listener(fol_listener, fol_temp).unwrap();
        let fol_db = fol_server.db.clone();
        stellar(move || async { fol_server.run().await });

        let follow_db = fol_db.clone();
        stellar(move || {
            elodin_db::follow::run_follower(
                elodin_db::follow::FollowConfig {
                    source_addr: src_addr,
                    target_packet_size: 1500,
                    reconnect_delay: Duration::from_millis(100),
                },
                follow_db,
            )
        });

        // Wait for backfill.
        assert!(
            wait_for_component_samples(&fol_db, component_id, 3, Duration::from_secs(5)).await,
            "follower should backfill 3 component samples"
        );
        assert!(
            wait_for_msg_count(&fol_db, msg_id, 2, Duration::from_secs(5)).await,
            "follower should backfill 2 messages"
        );

        // Verify metadata.
        fol_db.with_state(|state| {
            let meta = state.get_component_metadata(component_id);
            assert!(meta.is_some(), "follower should have component metadata");
            assert_eq!(meta.unwrap().name, "Follow Sensor");
            assert!(
                state.get_component(component_id).is_some(),
                "follower should have component schema"
            );
        });
        let fol_path = fol_db.path.clone();
        fol_db.with_state_mut(|state| {
            let log = state.get_or_insert_msg_log(msg_id, &fol_path).unwrap();
            let metadata = log.metadata();
            assert!(metadata.is_some(), "follower should have msg metadata");
            assert_eq!(metadata.unwrap().name, msg_name);
        });

        // Verify exact timestamps survived round-trip.
        fol_db.with_state(|state| {
            let c = state.get_component(component_id).unwrap();
            let (ts, data) = c
                .time_series
                .get_range(&(Timestamp(0)..Timestamp(i64::MAX)))
                .unwrap();
            assert_eq!(ts.len(), 3);
            assert_eq!(ts[0].0, 1_700_000_000_000_000);
            assert_eq!(ts[1].0, 1_700_000_000_100_000);
            assert_eq!(ts[2].0, 1_700_000_000_200_000);
            let values = <[f64]>::ref_from_bytes(data).unwrap();
            assert_eq!(values[0], 10.0);
            assert_eq!(values[1], 20.0);
            assert_eq!(values[2], 30.0);
        });

        // Post-connect: write 2 more component samples + 1 message.
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            send_f64_samples(
                &mut client,
                component_id,
                "Follow Sensor",
                vtable_id,
                &[
                    (Timestamp(1_700_000_000_300_000), 40.0),
                    (Timestamp(1_700_000_000_400_000), 50.0),
                ],
            )
            .await;

            let ts = Timestamp(1_700_000_000_350_000);
            let payload = 2u32.to_le_bytes();
            let mut pkt = LenPacket::msg_with_timestamp(msg_id, ts, payload.len());
            pkt.extend_from_slice(&payload);
            client.send(pkt).await.0.unwrap();
        }

        // Wait for real-time sync.
        assert!(
            wait_for_component_samples(&fol_db, component_id, 5, Duration::from_secs(5)).await,
            "follower should have 5 total component samples"
        );
        assert!(
            wait_for_msg_count(&fol_db, msg_id, 3, Duration::from_secs(5)).await,
            "follower should have 3 total messages"
        );

        // Verify all 5 timestamps + values.
        fol_db.with_state(|state| {
            let c = state.get_component(component_id).unwrap();
            let (ts, data) = c
                .time_series
                .get_range(&(Timestamp(0)..Timestamp(i64::MAX)))
                .unwrap();
            assert_eq!(ts.len(), 5, "should have exactly 5 samples (no duplicates)");
            let expected_ts = [
                1_700_000_000_000_000i64,
                1_700_000_000_100_000,
                1_700_000_000_200_000,
                1_700_000_000_300_000,
                1_700_000_000_400_000,
            ];
            let expected_vals = [10.0, 20.0, 30.0, 40.0, 50.0];
            let values = <[f64]>::ref_from_bytes(data).unwrap();
            for i in 0..5 {
                assert_eq!(ts[i].0, expected_ts[i], "component ts mismatch at {}", i);
                assert_eq!(values[i], expected_vals[i], "value mismatch at {}", i);
            }
        });

        // CSV + binary comparison.
        assert_exports_match(&src_db, &fol_db, None);
        assert_db_files_match(&src_db.path, &fol_db.path);
    }

    /// Covers: dual-writer to a followed component, independent local
    /// writer to a non-followed component.
    #[test]
    async fn test_follow_local_writers() {
        let (src_addr, _src_db, fol_addr, fol_db) = setup_follow_pair(1500).await.unwrap();

        let followed_id = ComponentId::new("followed_temp");
        let followed_vtable = 13u16.to_le_bytes();
        let local_id = ComponentId::new("local_video");
        let local_vtable = 14u16.to_le_bytes();

        // Source writes the followed component.
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            send_f64_samples(
                &mut client,
                followed_id,
                "Followed Temp",
                followed_vtable,
                &[(Timestamp(1000), 25.0)],
            )
            .await;
        }

        // Wait for follower to replicate.
        assert!(
            wait_for_component_samples(&fol_db, followed_id, 1, Duration::from_secs(5)).await,
            "follower should have replicated followed_temp"
        );

        // Verify it is tracked as followed.
        {
            let followed = fol_db.followed_components.read().unwrap();
            assert!(
                followed.contains(&followed_id),
                "followed_temp should be in followed_components"
            );
        }

        // Local client writes to the SAME followed component (dual writer).
        {
            let mut fol_client = Client::connect(fol_addr).await.unwrap();
            let vt = vtable([raw_field(
                0,
                8,
                timestamp(
                    raw_table(8, 8),
                    schema(PrimType::F64, &[], component(followed_id)),
                ),
            )]);
            fol_client
                .send(&VTableMsg {
                    id: followed_vtable,
                    vtable: vt,
                })
                .await
                .0
                .unwrap();
            sleep(Duration::from_millis(50)).await;

            let mut pkt = LenPacket::table(followed_vtable, 16);
            pkt.extend_aligned(&[999.0f64]);
            pkt.extend_aligned(&[2000i64]);
            fol_client.send(pkt).await.0.unwrap();
            flush(&mut fol_client).await;
        }

        // Still tracked as followed after local write.
        {
            let followed = fol_db.followed_components.read().unwrap();
            assert!(
                followed.contains(&followed_id),
                "followed_temp should still be in followed_components after local write"
            );
        }

        // Local client writes a DIFFERENT (non-followed) component.
        {
            let mut fol_client = Client::connect(fol_addr).await.unwrap();
            send_f64_samples(
                &mut fol_client,
                local_id,
                "Local Video",
                local_vtable,
                &[(Timestamp(2000), 99.0)],
            )
            .await;
            flush(&mut fol_client).await;
        }

        // local_video should NOT be in followed_components.
        {
            let followed = fol_db.followed_components.read().unwrap();
            assert!(
                !followed.contains(&local_id),
                "local_video should NOT be in followed_components"
            );
            assert!(
                followed.contains(&followed_id),
                "followed_temp should still be in followed_components"
            );
        }

        // Both components should exist.
        fol_db.with_state(|state| {
            assert!(state.get_component(followed_id).is_some());
            assert!(state.get_component(local_id).is_some());
        });
    }

    #[test]
    async fn test_db_reopen() {
        let temp_dir =
            std::env::temp_dir().join(format!("elodin_db_persistence_test_{}", fastrand::u64(..)));

        let component_id = ComponentId::new("subscription_test");
        let vtable_id = 1u16.to_le_bytes();
        let test_value = 123.45f64;

        // Define message type for testing
        #[derive(postcard_schema::Schema, serde::Deserialize, serde::Serialize)]
        struct TestMsg {
            value: u32,
            text: String,
        }

        let test_msg = TestMsg {
            value: 42,
            text: "Hello, persistence!".to_string(),
        };

        let set_msg_metadata = SetMsgMetadata {
            id: TestMsg::ID,
            metadata: MsgMetadata {
                name: "TestMessage".to_string(),
                schema: TestMsg::SCHEMA.into(),
                metadata: [("category".to_string(), "persistence_test".to_string())]
                    .into_iter()
                    .collect(),
            },
        };

        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server = Server::from_listener(listener, temp_dir.clone()).unwrap();
            let db = server.db.clone();
            stellar(move || async { server.run().await });

            let mut client = Client::connect(addr).await.unwrap();

            client
                .send(
                    &SetComponentMetadata::new(component_id, "Persistence Test Component")
                        .metadata(
                            [("unit".to_string(), "test_unit".to_string())]
                                .into_iter()
                                .collect(),
                        ),
                )
                .await
                .0
                .unwrap();

            let vtable = vtable([raw_field(
                0,
                8,
                schema(PrimType::F64, &[1], component(component_id)),
            )]);

            client
                .send(&VTableMsg {
                    id: vtable_id,
                    vtable,
                })
                .await
                .0
                .unwrap();

            let mut pkt = LenPacket::table(vtable_id, 8);
            pkt.extend_aligned(&[test_value]);
            client.send(pkt).await.0.unwrap();

            client.send(&set_msg_metadata).await.0.unwrap();

            client.send(&test_msg).await.0.unwrap();

            flush(&mut client).await;
            db.flush_all().unwrap();
        }

        let db = elodin_db::DB::open(temp_dir.clone()).unwrap();
        db.with_state_mut(|state| {
            let component = state.get_component_metadata(component_id).unwrap();
            assert_eq!(&component.name, "Persistence Test Component");
            let user_metadata: std::collections::HashMap<String, String> = component
                .metadata
                .iter()
                .filter(|(k, _)| !k.starts_with('_'))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            assert_eq!(
                user_metadata,
                [("unit".to_string(), "test_unit".to_string())]
                    .into_iter()
                    .collect()
            );
            let msg = state.get_or_insert_msg_log(TestMsg::ID, &temp_dir).unwrap();
            let msg_metadata = msg.metadata().unwrap();
            assert_eq!(msg_metadata, &set_msg_metadata.metadata);
            let (_, msg_data) = msg.latest().expect("missing msg");
            assert_eq!(msg_data, postcard::to_allocvec(&test_msg).unwrap());
        });
    }

    // ── Additional follow-mode tests ────────────────────────────────────

    /// Covers: reconnection dedup for both components and messages after
    /// a full source + follower restart.
    #[test]
    async fn test_follow_reconnection_dedup() {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        let src_dir =
            std::env::temp_dir().join(format!("elodin_db_dedup_src_{}", fastrand::u64(..)));
        let fol_dir =
            std::env::temp_dir().join(format!("elodin_db_dedup_fol_{}", fastrand::u64(..)));
        for d in [&src_dir, &fol_dir] {
            if d.exists() {
                let _ = std::fs::remove_dir_all(d);
            }
        }

        let component_id = ComponentId::new("dedup_test");
        let vtable_id = 20u16.to_le_bytes();
        let msg_name = "dedup_msg";
        let msg_id = impeller::types::msg_id(msg_name);

        // ── Era 1: write 3 component samples + 1 message ────────────────
        let src_listener_1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_addr_1 = src_listener_1.local_addr().unwrap();
        let src_server_1 = Server::from_listener(src_listener_1, &src_dir).unwrap();
        let _src_db_1 = src_server_1.db.clone();
        stellar(move || async { src_server_1.run().await });

        {
            let mut client = Client::connect(src_addr_1).await.unwrap();
            send_f64_samples(
                &mut client,
                component_id,
                "Dedup Test",
                vtable_id,
                &[
                    (Timestamp(1000), 10.0),
                    (Timestamp(2000), 20.0),
                    (Timestamp(3000), 30.0),
                ],
            )
            .await;

            client
                .send(&SetMsgMetadata {
                    id: msg_id,
                    metadata: MsgMetadata {
                        name: msg_name.to_string(),
                        schema: <impeller_wkt::OpaqueBytes as postcard_schema::Schema>::SCHEMA
                            .into(),
                        metadata: Default::default(),
                    },
                })
                .await
                .0
                .unwrap();
            sleep(Duration::from_millis(50)).await;

            let ts = Timestamp(1500);
            let payload = 0u32.to_le_bytes();
            let mut pkt = LenPacket::msg_with_timestamp(msg_id, ts, payload.len());
            pkt.extend_from_slice(&payload);
            client.send(pkt).await.0.unwrap();
        }
        sleep(Duration::from_millis(100)).await;

        // Start follower and wait for sync.
        let fol_listener_1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let fol_server_1 = Server::from_listener(fol_listener_1, &fol_dir).unwrap();
        let fol_db_1 = fol_server_1.db.clone();
        stellar(move || async { fol_server_1.run().await });

        let follow_db_1 = fol_db_1.clone();
        stellar(move || {
            elodin_db::follow::run_follower(
                elodin_db::follow::FollowConfig {
                    source_addr: src_addr_1,
                    target_packet_size: 1500,
                    reconnect_delay: Duration::from_millis(100),
                },
                follow_db_1,
            )
        });

        assert!(
            wait_for_component_samples(&fol_db_1, component_id, 3, Duration::from_secs(5)).await,
            "era 1: follower should have 3 samples"
        );
        assert!(
            wait_for_msg_count(&fol_db_1, msg_id, 1, Duration::from_secs(5)).await,
            "era 1: follower should have 1 message"
        );
        sleep(Duration::from_millis(200)).await;

        // ── Era 2: restart both, write 2 more samples + 1 message ───────
        let src_listener_2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_addr_2 = src_listener_2.local_addr().unwrap();
        let src_server_2 = Server::from_listener(src_listener_2, &src_dir).unwrap();
        let src_db_2 = src_server_2.db.clone();
        stellar(move || async { src_server_2.run().await });

        {
            let mut client = Client::connect(src_addr_2).await.unwrap();
            send_f64_samples(
                &mut client,
                component_id,
                "Dedup Test",
                vtable_id,
                &[(Timestamp(4000), 40.0), (Timestamp(5000), 50.0)],
            )
            .await;

            let ts = Timestamp(4500);
            let payload = 1u32.to_le_bytes();
            let mut pkt = LenPacket::msg_with_timestamp(msg_id, ts, payload.len());
            pkt.extend_from_slice(&payload);
            client.send(pkt).await.0.unwrap();
        }
        sleep(Duration::from_millis(200)).await;

        let fol_listener_2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let fol_server_2 = Server::from_listener(fol_listener_2, &fol_dir).unwrap();
        let fol_db_2 = fol_server_2.db.clone();
        stellar(move || async { fol_server_2.run().await });

        let follow_db_2 = fol_db_2.clone();
        stellar(move || {
            elodin_db::follow::run_follower(
                elodin_db::follow::FollowConfig {
                    source_addr: src_addr_2,
                    target_packet_size: 1500,
                    reconnect_delay: Duration::from_millis(100),
                },
                follow_db_2,
            )
        });

        // ── Final verification: exact counts, no duplicates ─────────────
        assert!(
            wait_for_component_samples(&fol_db_2, component_id, 5, Duration::from_secs(5)).await,
            "era 2: follower should have 5 samples (no duplicates)"
        );
        assert!(
            wait_for_msg_count(&fol_db_2, msg_id, 2, Duration::from_secs(5)).await,
            "era 2: follower should have 2 messages (no duplicates)"
        );

        fol_db_2.with_state(|state| {
            let c = state.get_component(component_id).unwrap();
            let (ts, data) = c
                .time_series
                .get_range(&(Timestamp(0)..Timestamp(i64::MAX)))
                .unwrap();
            assert_eq!(ts.len(), 5, "exactly 5 samples (no duplicates)");
            let values = <[f64]>::ref_from_bytes(data).unwrap();
            for i in 0..5usize {
                assert_eq!(ts[i].0, (i as i64 + 1) * 1000);
                assert_eq!(values[i], (i + 1) as f64 * 10.0);
            }
        });

        assert_exports_match(&src_db_2, &fol_db_2, Some("dedup_test*"));
        assert_db_files_match(&src_db_2.path, &fol_db_2.path);
    }

    /// Covers: dynamic component discovery after follower connects,
    /// round-robin batching with multiple components.
    #[test]
    async fn test_follow_dynamic_discovery() {
        let (src_addr, src_db, _fol_addr, fol_db) = setup_follow_pair(1500).await.unwrap();

        // Add 3 components dynamically, each with 2 samples.
        let mut component_ids = Vec::new();
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            for i in 0..3usize {
                let name = format!("dyn_comp_{}", i);
                let cid = ComponentId::new(&name);
                component_ids.push(cid);
                let vtable_id = (30 + i as u16).to_le_bytes();
                send_f64_samples(
                    &mut client,
                    cid,
                    &name,
                    vtable_id,
                    &[
                        (Timestamp((i as i64 + 1) * 1000), i as f64),
                        (Timestamp((i as i64 + 1) * 1000 + 500), i as f64 + 100.0),
                    ],
                )
                .await;
            }
        }

        // Wait for all 3 to replicate.
        for (i, &cid) in component_ids.iter().enumerate() {
            assert!(
                wait_for_component_samples(&fol_db, cid, 2, Duration::from_secs(5)).await,
                "follower should have 2 samples for dyn_comp_{}",
                i
            );
        }

        // Add 2 MORE components after the first batch.
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            for i in 3..5usize {
                let name = format!("dyn_comp_{}", i);
                let cid = ComponentId::new(&name);
                component_ids.push(cid);
                let vtable_id = (30 + i as u16).to_le_bytes();
                send_f64_samples(
                    &mut client,
                    cid,
                    &name,
                    vtable_id,
                    &[
                        (Timestamp((i as i64 + 1) * 1000), i as f64),
                        (Timestamp((i as i64 + 1) * 1000 + 500), i as f64 + 100.0),
                    ],
                )
                .await;
            }
        }

        // Wait for all 5 to replicate.
        for (i, &cid) in component_ids.iter().enumerate() {
            assert!(
                wait_for_component_samples(&fol_db, cid, 2, Duration::from_secs(5)).await,
                "follower should have 2 samples for dyn_comp_{}",
                i
            );
        }

        // Verify exact counts (no duplicates).
        fol_db.with_state(|state| {
            for (i, &cid) in component_ids.iter().enumerate() {
                let c = state.get_component(cid).unwrap();
                let (ts, _) = c
                    .time_series
                    .get_range(&(Timestamp(0)..Timestamp(i64::MAX)))
                    .unwrap();
                assert_eq!(
                    ts.len(),
                    2,
                    "dyn_comp_{} should have exactly 2 samples, got {}",
                    i,
                    ts.len()
                );
            }
        });

        assert_exports_match(&src_db, &fol_db, None);
        assert_db_files_match(&src_db.path, &fol_db.path);
    }

    /// Covers: multi-type replication (f64 array, f32 array, u64 scalar),
    /// message replication, CSV + binary data integrity.
    #[test]
    async fn test_follow_multi_type_integrity() {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        let src_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_addr = src_listener.local_addr().unwrap();
        let src_temp =
            std::env::temp_dir().join(format!("elodin_db_multi_src_{}", fastrand::u64(..)));
        if src_temp.exists() {
            let _ = std::fs::remove_dir_all(&src_temp);
        }
        let src_server = Server::from_listener(src_listener, src_temp).unwrap();
        let src_db = src_server.db.clone();
        stellar(move || async { src_server.run().await });

        let sample_count = 10usize;
        let timestamps: Vec<Timestamp> = (1..=sample_count)
            .map(|i| Timestamp(i as i64 * 1000))
            .collect();

        // f64[3] component (e.g., position vector).
        let pos_id = ComponentId::new("multi_pos");
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            send_timestamped_samples(
                &mut client,
                pos_id,
                "multi_pos",
                100u16.to_le_bytes(),
                PrimType::F64,
                &[3],
                &timestamps,
                |i| {
                    let x = i as f64;
                    let y = i as f64 * 2.0;
                    let z = i as f64 * 3.0;
                    [x, y, z].iter().flat_map(|v| v.to_le_bytes()).collect()
                },
            )
            .await;
        }

        // f32[2] component (e.g., control surfaces).
        let ctrl_id = ComponentId::new("multi_ctrl");
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            send_timestamped_samples(
                &mut client,
                ctrl_id,
                "multi_ctrl",
                101u16.to_le_bytes(),
                PrimType::F32,
                &[2],
                &timestamps,
                |i| {
                    let a = i as f32 * 0.5;
                    let b = -(i as f32);
                    [a, b].iter().flat_map(|v| v.to_le_bytes()).collect()
                },
            )
            .await;
        }

        // u64 scalar component (e.g., tick counter).
        let tick_id = ComponentId::new("multi_tick");
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            send_timestamped_samples(
                &mut client,
                tick_id,
                "multi_tick",
                102u16.to_le_bytes(),
                PrimType::U64,
                &[],
                &timestamps,
                |i| (i as u64).to_le_bytes().to_vec(),
            )
            .await;
        }

        // 5 messages.
        let msg_name = "multi_log";
        let msg_id = impeller::types::msg_id(msg_name);
        {
            let mut client = Client::connect(src_addr).await.unwrap();
            client
                .send(&SetMsgMetadata {
                    id: msg_id,
                    metadata: MsgMetadata {
                        name: msg_name.to_string(),
                        schema: <impeller_wkt::OpaqueBytes as postcard_schema::Schema>::SCHEMA
                            .into(),
                        metadata: Default::default(),
                    },
                })
                .await
                .0
                .unwrap();
            sleep(Duration::from_millis(50)).await;

            for i in 0..5u32 {
                let ts = Timestamp((i as i64 + 1) * 2000);
                let payload = i.to_le_bytes();
                let mut pkt = LenPacket::msg_with_timestamp(msg_id, ts, payload.len());
                pkt.extend_from_slice(&payload);
                client.send(pkt).await.0.unwrap();
            }
        }
        sleep(Duration::from_millis(100)).await;

        // Start follower.
        let fol_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let fol_temp =
            std::env::temp_dir().join(format!("elodin_db_multi_fol_{}", fastrand::u64(..)));
        if fol_temp.exists() {
            let _ = std::fs::remove_dir_all(&fol_temp);
        }
        let fol_server = Server::from_listener(fol_listener, fol_temp).unwrap();
        let fol_db = fol_server.db.clone();
        stellar(move || async { fol_server.run().await });

        let follow_db = fol_db.clone();
        stellar(move || {
            elodin_db::follow::run_follower(
                elodin_db::follow::FollowConfig {
                    source_addr: src_addr,
                    target_packet_size: 1500,
                    reconnect_delay: Duration::from_millis(100),
                },
                follow_db,
            )
        });

        // Wait for full sync.
        for (cid, expected) in [
            (pos_id, sample_count),
            (ctrl_id, sample_count),
            (tick_id, sample_count),
        ] {
            assert!(
                wait_for_component_samples(&fol_db, cid, expected, Duration::from_secs(5)).await,
                "follower should have {} samples for {:?}",
                expected,
                cid
            );
        }
        assert!(
            wait_for_msg_count(&fol_db, msg_id, 5, Duration::from_secs(5)).await,
            "follower should have 5 messages"
        );

        // CSV + binary comparison.
        src_db.flush_all().unwrap();
        fol_db.flush_all().unwrap();
        sleep(Duration::from_millis(100)).await;

        assert_exports_match(&src_db, &fol_db, None);
        assert_db_files_match(&src_db.path, &fol_db.path);
    }

    /// Verify that earliest_timestamp tracks actual data at runtime via
    /// update_min, and that DB::open() also computes it correctly from data
    /// when time_start_timestamp_micros is not explicitly set.
    #[test]
    async fn test_open_fixes_mismatched_timestamp_domains() {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        let temp_dir =
            std::env::temp_dir().join(format!("elodin_db_ts_mismatch_{}", fastrand::u64(..)));
        if temp_dir.exists() {
            let _ = std::fs::remove_dir_all(&temp_dir);
        }

        // Two components: one with initialization data at Timestamp(0) (like
        // TARGETMESSAGE on flight hardware), and one with only valid timestamps
        // (like BARMESSAGE).
        let target_id = ComponentId::new("target_test");
        let sensor_id = ComponentId::new("sensor_test");
        let schema = elodin_db::ComponentSchema::new(PrimType::F64, &[1]);

        // Monotonic timestamps: ~48 minutes from epoch (typical boot-time values)
        let monotonic_ts1 = Timestamp(2_878_000_000);
        let monotonic_ts2 = Timestamp(2_879_000_000);

        {
            let db = elodin_db::DB::create(temp_dir.clone()).unwrap();

            // After creation, time_start_timestamp_micros should NOT be set
            db.with_state(|state| {
                assert!(
                    state.db_config.time_start_timestamp_micros().is_none(),
                    "DB creation should NOT persist time_start_timestamp_micros (got {:?})",
                    state.db_config.time_start_timestamp_micros(),
                );
            });

            // In-memory earliest_timestamp starts at wall-clock (for apply_implicit_timestamp)
            let wall_clock_start = db.earliest_timestamp.latest();
            assert!(
                wall_clock_start.0 > 1_500_000_000_000_000,
                "in-memory earliest_timestamp should start at wall-clock (got {})",
                wall_clock_start.0,
            );

            // Insert both components
            db.with_state_mut(|state| {
                state
                    .insert_component(target_id, schema.clone(), &temp_dir)
                    .unwrap();
                state
                    .insert_component(sensor_id, schema.clone(), &temp_dir)
                    .unwrap();
            });

            db.with_state(|state| {
                let data = 42.0f64.to_le_bytes();

                // Target component: initialization data at Timestamp(0),
                // then real data -- mimics flight software writing defaults
                // before the monotonic clock starts.
                let target = state.get_component(target_id).unwrap();
                target.time_series.push_buf(Timestamp(0), &data).unwrap();
                target.time_series.push_buf(monotonic_ts1, &data).unwrap();

                // Sensor component: only valid monotonic timestamps
                let sensor = state.get_component(sensor_id).unwrap();
                sensor.time_series.push_buf(monotonic_ts1, &data).unwrap();
                sensor.time_series.push_buf(monotonic_ts2, &data).unwrap();
            });

            // Simulate the update_min/update_max calls that DBSink would make.
            // The guard filters Timestamp(0).
            for &ts in &[Timestamp(0), monotonic_ts1, monotonic_ts2] {
                db.last_updated.update_max(ts);
                if ts.0 > 0 {
                    db.earliest_timestamp.update_min(ts);
                }
            }

            // Verify earliest_timestamp tracked to the monotonic range, NOT to 0
            let earliest_live = db.earliest_timestamp.latest();
            assert!(
                earliest_live.0 > 0,
                "earliest_timestamp should NOT be pulled to 0 by initialization data (got {})",
                earliest_live.0,
            );
            assert_eq!(
                earliest_live.0, monotonic_ts1.0,
                "earliest_timestamp should track to first non-zero data timestamp"
            );

            db.flush_all().unwrap();
        }

        // Re-open and verify
        let db = elodin_db::DB::open(temp_dir.clone()).unwrap();
        let earliest = db.earliest_timestamp.latest();
        let last = db.last_updated.latest();

        assert!(
            earliest <= last,
            "earliest_timestamp ({}) must be <= last_updated ({}) after open",
            earliest.0,
            last.0,
        );
        assert!(
            earliest.0 > 0,
            "earliest_timestamp should not be 0 after re-open (got {})",
            earliest.0,
        );
        assert_eq!(
            earliest.0, monotonic_ts1.0,
            "earliest_timestamp should match the first non-zero data timestamp"
        );
        assert_eq!(
            last.0, monotonic_ts2.0,
            "last_updated should be the latest data timestamp"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    /// Verify that DB::open() correctly recovers earliest_timestamp when ALL
    /// components have dense data starting at timestamp 0 (e.g., simulations
    /// using relative time). This is the FT13 scenario where the `> 0` filters
    /// (from d5436a4) reject every component's start, producing a degenerate
    /// range that the editor displays as ~213 billion days.
    #[test]
    async fn test_open_dense_epoch_zero_data() {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        let temp_dir =
            std::env::temp_dir().join(format!("elodin_db_epoch_zero_{}", fastrand::u64(..)));
        if temp_dir.exists() {
            let _ = std::fs::remove_dir_all(&temp_dir);
        }

        let comp_a = ComponentId::new("rocket_pos");
        let comp_b = ComponentId::new("rocket_vel");
        let schema = elodin_db::ComponentSchema::new(PrimType::F64, &[1]);

        let time_step_us: i64 = 2_000; // 2ms time step
        let num_ticks: i64 = 100;

        {
            let db = elodin_db::DB::create(temp_dir.clone()).unwrap();

            db.with_state_mut(|state| {
                state
                    .insert_component(comp_a, schema.clone(), &temp_dir)
                    .unwrap();
                state
                    .insert_component(comp_b, schema.clone(), &temp_dir)
                    .unwrap();
            });

            db.with_state(|state| {
                let data = 1.0f64.to_le_bytes();

                let a = state.get_component(comp_a).unwrap();
                let b = state.get_component(comp_b).unwrap();

                // Two initialization points at timestamp 0, then dense 2ms data
                // — mirrors the FT13 flight test pattern.
                a.time_series.push_buf(Timestamp(0), &data).unwrap();
                a.time_series.push_buf(Timestamp(0), &data).unwrap();
                b.time_series.push_buf(Timestamp(0), &data).unwrap();
                b.time_series.push_buf(Timestamp(0), &data).unwrap();

                for tick in 1..num_ticks {
                    let ts = Timestamp(tick * time_step_us);
                    a.time_series.push_buf(ts, &data).unwrap();
                    b.time_series.push_buf(ts, &data).unwrap();
                }
            });

            // Simulate runtime update_min/update_max (the > 0 guard skips ts=0)
            for tick in 0..num_ticks {
                let ts = Timestamp(tick * time_step_us);
                db.last_updated.update_max(ts);
                if ts.0 > 0 {
                    db.earliest_timestamp.update_min(ts);
                }
            }

            db.flush_all().unwrap();
        }

        // Re-open — the degenerate-range fallback should recover
        let db = elodin_db::DB::open(temp_dir.clone()).unwrap();
        let earliest = db.earliest_timestamp.latest();
        let last = db.last_updated.latest();

        assert!(
            earliest < last,
            "earliest_timestamp ({}) must be < last_updated ({}) — degenerate range not recovered",
            earliest.0,
            last.0,
        );
        assert_eq!(
            earliest.0, 0,
            "earliest_timestamp should be 0 for dense epoch-zero data (got {})",
            earliest.0,
        );
        assert_eq!(
            last.0,
            (num_ticks - 1) * time_step_us,
            "last_updated should be the final tick timestamp"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    /// Verify that DB::open() preserves a negative (pre-1970) configured start
    /// timestamp — e.g. historical replays like the Apollo 11 lander example,
    /// whose epoch is 1969-07-20. The old `> 0` validity filters discarded the
    /// configured start and fell back to a degenerate range that had to be
    /// recovered by scanning the data.
    #[test]
    async fn test_open_negative_epoch_start() {
        let subscriber = tracing_subscriber::FmtSubscriber::new();
        let _ = tracing::subscriber::set_global_default(subscriber);

        let temp_dir =
            std::env::temp_dir().join(format!("elodin_db_negative_epoch_{}", fastrand::u64(..)));
        if temp_dir.exists() {
            let _ = std::fs::remove_dir_all(&temp_dir);
        }

        let comp = ComponentId::new("lander_pos");
        let schema = elodin_db::ComponentSchema::new(PrimType::F64, &[1]);

        // 1969-07-20T20:09:53.164Z in microseconds since the Unix epoch.
        let start_ts: i64 = -14_183_406_836_000;
        let time_step_us: i64 = 25_000;
        let num_ticks: i64 = 100;

        {
            let db = elodin_db::DB::create(temp_dir.clone()).unwrap();
            // The simulation sets the historical start timestamp explicitly.
            db.set_earliest_timestamp(Timestamp(start_ts)).unwrap();

            db.with_state_mut(|state| {
                state
                    .insert_component(comp, schema.clone(), &temp_dir)
                    .unwrap();
            });

            db.with_state(|state| {
                let data = 1.0f64.to_le_bytes();
                let c = state.get_component(comp).unwrap();
                for tick in 0..num_ticks {
                    let ts = Timestamp(start_ts + tick * time_step_us);
                    c.time_series.push_buf(ts, &data).unwrap();
                }
            });

            // Simulate runtime min/max tracking for nonzero timestamps.
            for tick in 0..num_ticks {
                let ts = Timestamp(start_ts + tick * time_step_us);
                db.last_updated.update_max(ts);
                if ts.0 != 0 {
                    db.earliest_timestamp.update_min(ts);
                }
            }

            db.flush_all().unwrap();
        }

        let db = elodin_db::DB::open(temp_dir.clone()).unwrap();
        let earliest = db.earliest_timestamp.latest();
        let last = db.last_updated.latest();

        assert_eq!(
            earliest.0, start_ts,
            "earliest_timestamp should preserve the negative configured start (got {})",
            earliest.0,
        );
        assert_eq!(
            last.0,
            start_ts + (num_ticks - 1) * time_step_us,
            "last_updated should be the final tick timestamp"
        );
        assert!(
            earliest < last,
            "earliest_timestamp ({}) must be < last_updated ({})",
            earliest.0,
            last.0,
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}

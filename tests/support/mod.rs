//! Disposable Docker fixtures without host ports, mounts or user credentials.
use std::process::{Command, Output};
use std::time::Duration;

pub struct Container {
    pub id: String,
    client: Vec<&'static str>,
}

impl Drop for Container {
    fn drop(&mut self) {
        let _ = Command::new("docker").args(["rm", "-f", &self.id]).output();
    }
}

fn checked(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

impl Container {
    pub fn start(network: &str, args: &[&str], client: Vec<&'static str>) -> Self {
        let id = checked(
            Command::new("docker")
                .args(["run", "--rm", "-d", "--network", network])
                .args(args)
                .output()
                .unwrap(),
        );
        Self {
            id: id.trim().into(),
            client,
        }
    }

    pub fn postgres(network: &str, pull: &str, separator: &'static str, poll_ms: u64) -> Self {
        let db = Self::start(
            network,
            &[pull, "-e", "POSTGRES_HOST_AUTH_METHOD=trust", "postgres:17"],
            vec![
                "psql",
                "-U",
                "postgres",
                "-XqAt",
                "-F",
                separator,
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
            ],
        );
        db.wait_ready(
            "SELECT 1 WHERE current_setting('listen_addresses') <> ''",
            poll_ms,
        );
        db
    }

    pub fn wait_ready(&self, ready: &str, poll_ms: u64) {
        for _ in 0..120 {
            let out = self.exec(ready);
            if out.status.success() && out.stdout == b"1\n" {
                return;
            }
            std::thread::sleep(Duration::from_millis(poll_ms));
        }
        panic!("{} startup timed out", self.client[0]);
    }

    pub fn exec(&self, sql: &str) -> Output {
        Command::new("docker")
            .args(["exec", &self.id])
            .args(&self.client)
            .arg(sql)
            .output()
            .unwrap()
    }

    pub fn query(&self, sql: &str) -> String {
        checked(self.exec(sql))
    }
}

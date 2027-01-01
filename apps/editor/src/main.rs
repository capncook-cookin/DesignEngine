use std::path::PathBuf;

fn main() {
    env_logger::init();
    let mut graph_path: Option<PathBuf> = None;
    let mut perform = false;
    let mut interactive = true;
    let mut bench_secs: Option<f64> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--graph" => {
                graph_path = args.next().map(PathBuf::from);
            }
            "--perform" => {
                perform = true;
            }
            "--no-input" => {
                interactive = false;
            }
            "--bench" => {
                bench_secs = args.next().and_then(|v| v.parse().ok());
            }
            _ => {
                eprintln!("usage: editor [--graph <path>] [--perform] [--no-input] [--bench <secs>]");
                std::process::exit(2);
            }
        }
    }
    let event_loop = match winit::event_loop::EventLoop::new() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("event loop: {e}");
            std::process::exit(1);
        }
    };
    let mut app = editor::app::EditorApp::new(graph_path, perform, interactive, bench_secs);
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("editor exited with error: {e}");
        std::process::exit(1);
    }
}

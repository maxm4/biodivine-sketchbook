use biodivine_sketchbook::inference::inference_results::InferenceResults;
use biodivine_sketchbook::inference::inference_solver::InferenceSolver;
use biodivine_sketchbook::inference::inference_type::InferenceType;
use biodivine_sketchbook::inference::results_export::export_results;
use biodivine_sketchbook::logging;
use biodivine_sketchbook::sketchbook::Sketch;

use biodivine_sketchbook::sketchbook::properties::DynProperty;
use clap::Parser;
use std::fs::File;
use std::io::Read;
use std::sync::mpsc;
use std::sync::mpsc::{Receiver, Sender};

use tempfile::NamedTempFile;

/// Structure to collect CLI arguments
#[derive(Parser)]
#[clap(
    author = "Ondřej Huvar (revision: Maxime Mahout)",
    version,
    about = "Run simplified BN inference using provided PSBN and fixed point-data."
)]
struct Arguments {
    /// Path to a file with PSBN model in AEON format.
    psbn_path: String,

    /// Path to a file with fixed-point dataset in CSV format.
    csv_path: String,

    /// Export path for the zip with the results.
    results_path: String,

    /// Trap spaces should be minimal?
    #[arg(long)]
    minimal: bool,

    /// Trap spaces should be essential?
    #[arg(long)]
    essential: bool,

    /// Observation limit? Optional flag: None if omitted
    #[arg(short, long)]
    obsLimit: Option<usize>,
    
    /// Time limit in whole seconds (1 or more)
    #[arg(short, long, value_parser = clap::value_parser!(u64).range(1..))]
    timeout: u64,
}

/// Copies the header + first `limit` data rows of `src` into a temp file.
/// The file is deleted when the returned value is dropped.
pub fn limit_csv(src: &str, limit: usize) -> NamedTempFile {
    let mut reader = csv::Reader::from_path(src).expect("cannot open csv");
    let headers = reader.headers().expect("cannot read header").clone();

    let tmp = tempfile::Builder::new()
        .prefix("limited_")
        .suffix(".csv")
        .tempfile()
        .expect("cannot create temp file");

    {
        let mut writer = csv::Writer::from_writer(tmp.as_file());
        writer.write_record(&headers).expect("cannot write header");
        for record in reader.records().take(limit) {
            writer.write_record(&record.expect("bad csv row")).expect("cannot write row");
        }
        writer.flush().expect("cannot flush");
    }
    
    tmp
}

/// Create an inference solver, run the inference on a given sketch, and return results.
/// In the end, export the symbolic results to a specified path.
pub fn run_inference(sketch: &Sketch, export_path: &str) -> InferenceResults {
    // Create a new inference solver, and set up communication channels.
    let (send_channel, rec_channel): (Sender<String>, Receiver<String>) = mpsc::channel();
    let mut solver = InferenceSolver::new(send_channel);

    // Run the inference and discard all progress messages intended to be sent to GUI.
    let results = solver
        .run_inference_modular(InferenceType::FullInference, sketch.clone(), true, true)
        .expect("The computation was not successful.");
    loop {
        if rec_channel.try_recv().is_err() {
            break;
        }
    }

    // Export the results.
    let finished_solver = solver
        .to_finished_solver()
        .expect("Solver did not successfully finish.");
    export_results(export_path, &finished_solver, sketch).expect("Error exporting results.");

    results
}

// Runs inference and displays results
pub fn run_inference_and_display_results(sketch: &Sketch, export_path: &str) {
    let inference_results = run_inference(sketch, export_path);

    // Print simple results summary
    println!(
        "Number of candidates: {}",
        inference_results.num_sat_networks
    );
    println!("Computation time: {}ms", inference_results.comp_time);
    println!("Exported results to {}\n", export_path);
}

// For MacOS and Linux
#[cfg(unix)]
pub fn run_inference_with_timeout(secs: u64, sketch: &Sketch, export_path: &str) {

    use nix::sys::{signal::{kill, Signal}, wait::{waitpid, WaitPidFlag, WaitStatus}};
    use nix::unistd::{fork, ForkResult};
    use std::{thread::sleep, time::{Duration, Instant}};

    match unsafe { fork() }.unwrap() {
        // the copy that runs your code
        ForkResult::Child => {
            run_inference_and_display_results(sketch, export_path);
        },

        // the original: wait up to N seconds, kill the copy if it's still running
        ForkResult::Parent { child } => {
            let end = Instant::now() + Duration::from_secs(secs);
            while Instant::now() < end {
                if waitpid(child, Some(WaitPidFlag::WNOHANG)).unwrap() != WaitStatus::StillAlive {
                    return;
                }
                sleep(Duration::from_millis(10));
            }
            kill(child, Signal::SIGKILL).unwrap();
            waitpid(child, None).unwrap();
            println!("Killed after timeout of {}s", secs);
        }
    }

}

// Fallback for Windows
#[cfg(not(unix))]
pub fn run_inference_with_timeout(_secs: u64, sketch: &Sketch, export_path: &str) {
    eprintln!("warning: timeouts are not supported on this platform, running without a limit");
    run_inference_and_display_results(sketch, export_path);
}

// Main function, handling arguments
fn main() {
    logging::disable_logging();
    let args = Arguments::parse();
    println!("Input model: `{}`", args.psbn_path,);
    println!("Input data: `{}`", args.csv_path,);
    println!("Running inference with trap-space specification...");

    // Minimal and essential flags
    let minimal = args.minimal;
    let essential = args.essential;

    // Load the aeon file contents and parse PSBN into an sketch instance
    let mut sketch_file =
        File::open(args.psbn_path.as_str()).expect("Provided aeon file does not exist.");
    let mut file_contents = String::new();
    sketch_file
        .read_to_string(&mut file_contents)
        .expect("Error reading provided aeon file.");
    let mut sketch = Sketch::from_aeon(&file_contents).expect("Error parsing the sketch.");

    let tmp;
    let csv_path: &str;
    if let Some(limit) = args.obsLimit {
        tmp = limit_csv(&args.csv_path, limit);
        csv_path = tmp.path().to_str().expect("temp path is not valid UTF-8");
    } else {
        csv_path = args.csv_path.as_str();
    };

    // Process the csv data and add it to the sketch
    let data_id_str = "fps_data";
    sketch
        .load_dataset(data_id_str, csv_path)
        .expect("Error processing provided csv data file.");

    // Add fixed-point property referencing all observations of the dataset
    let prop_id_str = "fps_property";
    let dataset_id = sketch.observations.get_dataset_id(data_id_str).unwrap();
    let property = DynProperty::mk_trap_space(prop_id_str, Some(dataset_id), None, minimal, essential | minimal);
    sketch
        .properties
        .add_dynamic_by_str(prop_id_str, property)
        .unwrap();

    // Parse number of seconds and run timeout
    let secs = args.timeout;
    run_inference_with_timeout(secs, &sketch, &args.results_path)
}

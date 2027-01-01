# HPC DAG Scheduler Research Baseline

A research platform for studying how to schedule interdependent mathematical tasks across a cluster
of identical machines so that the entire computation finishes as early as possible.

The repository provides the workloads, the cluster tooling, and the execution interface. The
scheduling policy is the subject of study and the only component intended to vary between
experiments.

| If you want to… | Read |
| --- | --- |
| Understand the research (no HPC, cloud, or C++ knowledge needed) | [1. Research problem](#1-research-problem) |
| Install everything and run an experiment | [2. Setup](#2-setup) |
| Learn what the cluster is and how the code is organised | [3. System architecture](#3-system-architecture) |
| Resolve an error | [4. Troubleshooting](#4-troubleshooting) |

---

## 1. Research problem

### 1.1 Problem summary

A computation is divided into tasks, some of which require the results of others. Several identical
machines are available. **Which machine should run each task, and in what order, to minimise the
total completion time?**

Distributing tasks allows them to run in parallel, but results must then be sent between machines.
A good schedule balances these two effects.

### 1.2 Worked example

Task `A` must finish before `B` and `C` can start. Task `D` requires the results of both.

```mermaid
flowchart LR
    A["A (1 s)"] --> B["B (4 s)"]
    A --> C["C (4 s)"]
    B --> D["D (1 s)"]
    C --> D
```

A single machine needs 1 + 4 + 4 + 1 = 10 s. Two machines can run `B` and `C` simultaneously, but
must exchange results:

| Time to send one result | One machine | Best use of two machines | Optimal choice |
| --- | --- | --- | --- |
| 1 s | 10 s | 7 s | Two machines |
| 5 s | 10 s | 11 s | One machine |

The tasks are identical in both rows. Communication cost alone changes the optimal schedule.

### 1.3 Terminology

| Term | Definition |
| --- | --- |
| Task | One mathematical operation on arrays of numbers, such as a matrix addition |
| Dependency `u → v` | Task `v` requires the output of task `u` |
| DAG | Directed acyclic graph: all tasks and their dependencies, with no circular dependencies |
| Machine | One worker computer. All machines are identical |
| Schedule | The machine and start time assigned to every task |
| Policy | The algorithm that produces a schedule. This is the object of study |
| Makespan | Time from the start of a run until its last task finishes. This is the quantity to minimise |

Other documents in this repository refer to tasks as *nodes*. Cluster software uses the same word for
machines, so this section avoids it.

### 1.4 Formal definition

**Given**

- a DAG `G = (V, E)` of tasks and dependencies;
- for each task `v`, its estimated work `w(v)` in arithmetic operations and its output size `b(v)`
  in bytes. Both are known before execution because all array shapes and number formats are known;
- `n` identical machines connected by a network.

**Choose** a machine `m(v)` and a start time `s(v) ≥ 0` for every task `v`.

**Subject to**, where `d(v)` is the duration of `v` and `c(u)` is the time to send the output of `u`:

1. *Exclusivity.* Tasks assigned to the same machine do not overlap.
2. *Precedence.* For every dependency `u → v`:
   - `s(v) ≥ s(u) + d(u)` if both tasks run on the same machine;
   - `s(v) ≥ s(u) + d(u) + c(u)` otherwise.

**Minimise** the makespan: the maximum of `s(v) + d(v)` over all tasks `v`.

The durations `d(v)` and `c(u)` depend on hardware and are not known exactly in advance. A standard
first approximation is:

- `d(v) ≈ w(v) / speed`
- `c(u) ≈ latency + b(u) / bandwidth`

The problem is NP-hard in general: no known algorithm is both efficient and always optimal. Research
therefore focuses on heuristics and on the conditions under which they succeed or fail.

### 1.5 Research questions

1. Which policies achieve the lowest makespan, and for which kinds of DAG?
2. What information does a policy need: task cost, output size, graph position, or a combination?
3. At what point do additional machines stop reducing the makespan, or begin to increase it?
4. How accurately does the cost model in 1.4 predict measured runs, and does a more accurate model
   produce better schedules?

### 1.6 Constraints

| Fixed across compared runs | Open to experimentation |
| --- | --- |
| The DAG, including array sizes and random seeds | Assignment of tasks to machines |
| The mathematical operation performed by each task | Order in which ready tasks run |
| Tasks are indivisible and run on one machine | Planning before the run, during it, or both |
| Tasks are not paused or moved once started | Methods for estimating task and transfer time |
| Each task runs exactly once | Deliberately leaving a machine idle |
| Machines are identical and run one task at a time | Number of machines `n`, as an experimental variable |

The following rules also apply:

- **Full visibility.** A policy may inspect the entire DAG before execution.
- **Decision cost.** Time spent making decisions during a run counts towards the makespan. Planning
  time before a run is reported separately.
- **Shared coordinator.** The coordinating process shares a machine with one worker, so an expensive
  policy slows that worker.
- **Finite memory.** A schedule that exhausts a machine's memory is a failed run.
- **Generality.** A policy may not identify a benchmark by name or apply benchmark-specific rules.

**Out of scope:** changes to the mathematics, optimisation of individual operations, mixed machine
types, multiple DAGs sharing a cluster, recovery from machine failure, and minimisation of monetary
cost or energy.

### 1.7 Evaluation

Two quantities bound the performance of every schedule:

- **Total work `W`**: the sum of all task durations, approximately the single-machine makespan.
- **Critical path `S`**: the duration of the longest chain of dependent tasks.

> **makespan ≥ max(S, W / n)**, and therefore **speedup ≤ W / S**

Calculate `W / S` before each experiment. If it is close to 1, the DAG is effectively sequential and no
policy can accelerate it substantially. These bounds ignore communication, so the true optimum may be
higher.

| Metric | Definition | Interpretation |
| --- | --- | --- |
| Makespan | Measured completion time | Lower is better |
| Speedup | Single-machine makespan / makespan | Benefit gained from parallelism |
| Efficiency | Speedup / `n` | 1.0 indicates no wasted machine time |
| Ratio to bound | Makespan / max(S, W / n) | 1.0 is provably optimal |

### 1.8 Experimental method

1. **Select** a research question and relevant workloads from the
   [benchmark catalogue](workloads/README.md). It contains 38 workloads, including controls that favour simple
   policies, adversarial ones designed to expose specific weaknesses, and nine drawn from
   quantitative research.
2. **Characterise** each DAG: `W`, `S`, `W / S`, and the distribution of task sizes.
3. **State a falsifiable hypothesis.** For example: "On workloads with highly uneven tasks,
   critical-path ordering reduces the makespan by at least 20% relative to round-robin on four
   machines."
4. **Select baselines**, including at least a single machine and one simple policy.
5. **Vary one factor at a time**: the policy, `n`, or the workload.
6. **Repeat** each configuration at least five times. Report the median and spread, and document any
   discarded warm-up runs.
7. **Explain** the outcome. Attribute lost time to idle machines, communication, task order, or
   decision cost.

Common policies suitable as baselines:

| Policy | Rule | Expected weakness |
| --- | --- | --- |
| Round-robin | Assign tasks to machines in turn | Ignores cost and communication |
| Greedy | Assign the next ready task to the first free machine | Ignores urgency |
| Locality-first | Run each task where its inputs are stored | Can overload a few machines |
| Critical-path-first | Prioritise the task with the longest remaining chain | Depends on accurate cost estimates |
| HEFT | Critical-path order, placed for the earliest finish time | Does not look ahead |
| Work stealing | Idle machines take tasks from busy machines | Can cause poorly timed data transfers |

### 1.9 Expected deliverables

A complete contribution contains:

- the research question and hypothesis;
- a description of the policy sufficient for reimplementation;
- the workloads and values of `n` tested;
- the metrics in 1.7, compared with the baselines;
- an analysis of where the policy succeeds, where it fails, and why.

Negative results are valid contributions when they are explained.

---

## 2. Setup

### 2.1 Requirements

**Computer.** Ubuntu 24.04 on x86-64, either native or under WSL 2. The engine is compiled locally and
copied to the cluster, so the two systems must match. On other platforms, use an Ubuntu 24.04 x86-64
virtual machine. Under WSL, store the repository and keys in the Linux home directory rather than
`/mnt/c`.

**Accounts and credentials.**

| Item | Ownership | Purpose |
| --- | --- | --- |
| AWS account | Team | Contains and is billed for all resources |
| IAM user and access key | Individual | Authorises your computer to manage AWS resources |
| SSH key pair | Individual | Authorises login to a cluster's head node |
| Cluster | Individual by default | Runs experiments |
| S3 bucket | Project | Stores the script that installs the engine's dependencies on each machine |

The access key and SSH key pair are not interchangeable. Each cluster accepts only the key pair it
was created with, unless its owner [adds others](#212-sharing-a-cluster-optional).

**Naming convention.** Commands in this guide use `my-*` placeholders. Replace each one with your own
name. The examples show the names a user called `booleancube` might choose:

| Resource | Placeholder | Example | Must be unique within |
| --- | --- | --- | --- |
| AWS profile | `my-aws-profile` | `hpc-booleancube` | Your computer |
| Cluster | `my-cluster` | `hpc-booleancube` | AWS account and region |
| SSH key pair | `my-keypair` | `hpc-booleancube-key` | AWS account and region |

The S3 bucket is the exception: the whole project shares `hpc-dag-scheduling-bootstrap`, so its name
does not change.

Sections 2.2 to 2.4 require no AWS account and incur no cost.

### 2.2 Install the tools

System packages:

```bash
sudo apt update
sudo apt install -y git curl unzip rsync openssh-client
```

[uv](https://docs.astral.sh/uv/), which manages Python and all Python packages:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

[nvm](https://github.com/nvm-sh/nvm), which installs Node.js, a requirement of AWS ParallelCluster:

```bash
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.42.0/install.sh | bash
```

[AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) version 2:

```bash
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
unzip -q /tmp/awscliv2.zip -d /tmp
sudo /tmp/aws/install
```

[Claude Code](https://code.claude.com/docs/en/setup), an optional AI coding assistant that requires a
paid Claude plan or an Anthropic Console account:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

Open a new terminal, install Node.js, and verify the installation:

```bash
nvm install --lts
uv --version
node --version
aws --version
claude --version      # if installed; run `claude` to log in
```

### 2.3 Install the project

```bash
git clone https://github.com/BooleanCube/hpc-dag-scheduling.git
cd hpc-dag-scheduling
uv sync                                                    # Python packages, including pcluster
bash hpcctl/src/hpcctl/bootstrap/install_engine_deps.sh    # C++ compiler and MPI (uses sudo)
```

Run all subsequent commands from the repository root.

### 2.4 Verify the local installation

```bash
uv run pcluster version
uv run hpcctl boot --dry-run

cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build
uv run python workloads/tiny_allops_001.py > /tmp/tiny.json
mpirun -np 3 --oversubscribe engine/build/bin/engine --dag /tmp/tiny.json
```

The final line of output should begin with `ENGINE_OK ranks=3`. The dry run contacts no external
service; `<<<UNSET:...>>>` marks settings that have not been configured yet.

### 2.5 Configure AWS access

**Account administrator.** Create one IAM user per person under *IAM → Users → Create user*. Cluster
creation requires permission to create IAM roles. `AdministratorAccess` is the simplest option, and is
appropriate only for an account dedicated to this research. Do not create access keys for the root
user.

**Each user.** Create an access key under *IAM → Users → (your user) → Security credentials → Create
access key → Command Line Interface*. The secret is displayed only once. Store it in a named profile:

```bash
aws configure --profile my-aws-profile
```

| Prompt | Value |
| --- | --- |
| AWS Access Key ID | From the console |
| AWS Secret Access Key | From the console |
| Default region name | `us-east-1` |
| Default output format | `json` |

Activate the profile for sections 2.6 to 2.9 and confirm your identity:

```bash
export AWS_PROFILE=my-aws-profile AWS_REGION=us-east-1
aws sts get-caller-identity
```

Credentials are stored in `~/.aws/credentials`. Do not share them, commit them, or copy them into
`.env`.

### 2.6 Create an SSH key pair

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
aws ec2 create-key-pair --key-name my-keypair --key-type ed25519 \
  --query KeyMaterial --output text > ~/.ssh/my-keypair.pem
chmod 400 ~/.ssh/my-keypair.pem
```

The `ed25519` type is required: the cluster's Ubuntu 24.04 image rejects the AWS default, RSA. AWS does
not retain the private key, so a lost file must be replaced with a new key pair. Key pairs are specific
to one region.

### 2.7 Choose a subnet

A subnet is a portion of the AWS network located in one availability zone. List the suitable subnets:

```bash
aws ec2 describe-subnets \
  --query 'Subnets[?MapPublicIpOnLaunch].[SubnetId,AvailabilityZone]' --output table
```

**Any subnet in this list may be used**, provided that its zone offers the required machine type. To
list the zones that offer the default compute machine:

```bash
aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters Name=instance-type,Values=c5.large \
  --query 'InstanceTypeOfferings[].Location' --output text
```

Record one `subnet-...` ID, and use the same subnet for all runs that will be compared. If the first
list is empty, create a default network with `aws ec2 create-default-vpc` and repeat the command.

### 2.8 Verify access to the shared S3 bucket

`boot` uploads the script that installs the engine's dependencies to `hpc-dag-scheduling-bootstrap`,
and each new machine downloads it from there. The bucket holds nothing specific to a researcher, so the
whole project uses one. Confirm that you can reach it:

```bash
aws s3 ls s3://hpc-dag-scheduling-bootstrap
```

No error means that you have access; an empty bucket prints nothing. If the bucket does not exist yet,
the account administrator creates it **once**:

```bash
aws s3 mb s3://hpc-dag-scheduling-bootstrap
```

Bucket names are unique across all of AWS. A project running in a different AWS account must therefore
create a bucket under another name and set `HPCCTL_BOOTSTRAP_BUCKET` accordingly.

### 2.9 Check the vCPU quota

New AWS accounts often have a low limit on concurrent virtual CPUs:

```bash
aws service-quotas get-service-quota --service-code ec2 --quota-code L-1216C47A \
  --query Quota.Value
```

With the default machine types, `n` machines require `2n + 2` vCPUs: 10 for `n = 4`, and 34 for the
configured maximum of 16. Request an increase through the *Service Quotas* console if necessary.

### 2.10 Configure the project

Create a private configuration file from the template:

```bash
cp hpcctl/.env.example hpcctl/.env
chmod 600 hpcctl/.env
nano hpcctl/.env
```

Set the following variables:

| Variable | Description | Example | Section |
| --- | --- | --- | --- |
| `AWS_PROFILE` | AWS profile name | `hpc-booleancube` | 2.5 |
| `AWS_REGION` | Region containing your resources | `us-east-1` | 2.5 |
| `HPCCTL_CLUSTER_NAME` | Cluster name | `hpc-booleancube` | 2.1 |
| `HPCCTL_KEY_NAME` | Key pair name, without `.pem` | `hpc-booleancube-key` | 2.6 |
| `HPCCTL_SSH_KEY_PATH` | Path to the private key file | `~/.ssh/hpc-booleancube-key.pem` | 2.6 |
| `HPCCTL_HEAD_SUBNET_ID` | Any subnet from the list | `subnet-...` | 2.7 |

Keep `HPCCTL_BOOTSTRAP_BUCKET=hpc-dag-scheduling-bootstrap`, which is already set in the template.

Leave these variables unset:

- `HPCCTL_COMPUTE_SUBNET_ID`: compute machines then use the head node's subnet.
- `HPCCTL_HEAD_NODE_HOST`: the address is then discovered automatically.

All other variables have working defaults, documented in [`.env.example`](hpcctl/.env.example).

Remove the `# ` in front of the three variables that are commented out. Load the configuration once in
**each new terminal**, then validate it:

```bash
set -a && . hpcctl/.env && set +a
aws sts get-caller-identity
uv run hpcctl boot --dry-run --strict
```

The last command fails if a required variable is still unset. It cannot tell whether AWS accepts the
values.

The file is never loaded automatically, because the tool can incur costs.

### 2.11 Run an experiment

> **Billing starts with `boot` and ends only with `destroy`.** An idle cluster costs approximately
> $1.30 per day, and each compute machine approximately $0.085 per hour while running
> ([details](hpcctl/README.md#cost-us-east-1-on-demand-defaults)). Closing the terminal or shutting
> down your computer does not stop the cluster.

| Step | Command | Notes |
| --- | --- | --- |
| 1. Create the cluster | `uv run hpcctl boot` | Approximately 15 minutes |
| 2. Check its status | `uv run hpcctl status --no-queue` | Continue at `CREATE_COMPLETE` |
| 3. Deploy the engine | `uv run hpcctl deploy` | Compiles and uploads |
| 4. Submit a workload | `uv run hpcctl submit workloads/tiny_allops_001.py -n 2` | Uses two machines and prints a job ID |
| 5. Monitor the queue | `uv run hpcctl status` | The first job waits about five minutes for machines |
| 6. Download the results | `uv run hpcctl result <job id>` | Saved to `results/<job id>/` |
| 7. Delete the cluster | `uv run hpcctl destroy` | Also deletes the shared disk; download results first |

A successful log contains `ENGINE_OK`. Every command accepts `--dry-run`, which displays the intended
actions without performing them.

### 2.12 Sharing a cluster (optional)

By default, each user creates a separate cluster. To grant a colleague access to an existing one:

1. The colleague derives their public key and sends it to the owner. The `.pem` file itself must never
   be shared.

   ```bash
   ssh-keygen -y -f ~/.ssh/my-keypair.pem
   ```

2. The owner logs in to the head node:

   ```bash
   uv run pcluster ssh --region "$AWS_REGION" --cluster-name "$HPCCTL_CLUSTER_NAME" \
     -i ~/.ssh/my-keypair.pem
   ```

   and, on the head node, authorises the key:

   ```bash
   echo '<public key>' >> ~/.ssh/authorized_keys
   ```

3. The colleague sets `HPCCTL_CLUSTER_NAME` and `AWS_REGION` to the owner's values, and retains their own
   `AWS_PROFILE` and `HPCCTL_SSH_KEY_PATH`.

All users of a shared cluster have the same login, deployed engine, and job queue. A deployment by one
user replaces the engine for everyone. Only the owner should run `boot` and `destroy`, and access must be
granted again after each `boot`.

---

## 3. System architecture

### 3.1 Cluster

There is no permanent server. Each cluster exists only between `boot` and `destroy`, and has two kinds
of machine:

- **Head node.** One machine that runs for the lifetime of the cluster. It accepts logins, manages the
  job queue, and starts and stops compute nodes. It performs none of the measured computation.
- **Compute nodes.** The *machines* of section 1. They start when a job requires them and stop after
  approximately 10 idle minutes.

```mermaid
flowchart LR
    You["Your computer<br/>hpcctl"]
    CF["AWS CloudFormation"]
    subgraph Cluster["Cluster"]
        Head["Head node<br/>login and job queue (Slurm)"]
        Disk[("/shared disk<br/>engine, workloads, results")]
        C1["Compute node 1"]
        C2["Compute node n"]
    end
    You -- "boot, destroy (access key)" --> CF
    CF -- "creates, deletes" --> Head
    You -- "deploy, submit, result (SSH key)" --> Head
    Head -- "starts, stops" --> C1 & C2
    Head --- Disk
    C1 & C2 -- "read, write" --> Disk
    C1 <-- "task results (MPI)" --> C2
```

| Command | Effect |
| --- | --- |
| `boot` | AWS CloudFormation creates the head node, shared disk, permissions, and network rules |
| `submit` | The job enters the queue; the head node starts additional compute nodes if required |
| `destroy` | All cluster resources are deleted, including the shared disk |

**Head node address.** The public IP address normally remains the same while the head node is running.
It changes if the head node is stopped and restarted, and each `boot` creates a new head node with a new
address. `hpcctl` looks up the current address automatically. This project does not reserve a fixed
address (an AWS *Elastic IP*).

### 3.2 Repository

```mermaid
flowchart LR
    Workloads["/workloads<br/>DAG scripts"] --> V["/frontend<br/>builds and validates the DAG"]
    V --> S["/shared<br/>file format"]
    S --> E["/engine<br/>schedules and computes"]
    H["/hpcctl<br/>manages the cluster"] -. "deploys and launches" .-> E
    E --> R["Results"]
```

| Path | Contents |
| --- | --- |
| [`/workloads`](workloads/README.md) | Benchmark workloads and guidance on interpreting them |
| [`/frontend`](frontend/README.md) | Python library that describes computations as DAGs |
| [`/shared`](shared/dag_schema.json) | File format connecting `/frontend` to `/engine` |
| [`/engine`](engine/README.md) | C++/MPI program that executes DAGs and contains the scheduling policy |
| [`/hpcctl`](hpcctl/README.md) | Cluster management tool: commands, costs, and design |

**Operations.** A workload is built from 16 operations, each a single task that the engine computes:

| Group | Operations |
| --- | --- |
| Source | `init`: random values, zeros, ones, or the identity matrix |
| Elementwise | `add`, `multiply`, `divide`, `scale`, `mod`, `sqrt` |
| Linear algebra | `dot_product`, `cross_product`, `transpose`, `cholesky`, `solve_triangular` |
| Layout | `slice`, `concat` |
| Ordering | `sort`, `pct_rank` |

About 90 larger functions, such as `exp`, `rolling_corr`, `regress`, and `black_scholes`, expand into
these operations. See the [guide to writing workloads](frontend/README.md).

**Inputs.** A workload contains no data. Each input is an `init` operation with a shape and a random
seed, and the engine generates its values on the cluster, so nothing large is ever uploaded.

**Separation of responsibilities.** Python validates the DAG but performs none of its mathematics. The
engine performs the mathematics but does not validate logic. Mismatched shapes, circular dependencies,
and similar errors are rejected before a workload reaches the cluster. The engine handles only runtime
failures, such as memory exhaustion, communication errors, and invalid numerical results.

### 3.3 Security

Credentials, private keys, and cluster addresses must not be committed. `.gitignore` excludes `.env`,
key files, and JSON and YAML configuration, except for the shared file format, CI definitions, and
`*.example.*` templates.

---

## 4. Troubleshooting

| Symptom | Probable cause | Resolution |
| --- | --- | --- |
| `config profile (...) could not be found` | `AWS_PROFILE` does not match a profile | Run `aws configure list-profiles` and correct `.env` |
| AWS reports the wrong user | Exported access keys override the profile | `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN` |
| Missing configuration (exit code 3) | `.env` is not loaded in this terminal | `set -a && . hpcctl/.env && set +a` |
| `pcluster` is not on PATH | Python packages are missing or out of date | Run `uv sync` from the repository root |
| `Permission denied (publickey)` | The SSH key does not match the cluster's key pair | Check `HPCCTL_KEY_NAME` and `HPCCTL_SSH_KEY_PATH`, or [request access](#212-sharing-a-cluster-optional) |
| `UNPROTECTED PRIVATE KEY FILE` | Key file permissions are too open | `chmod 400` the `.pem` file |
| Job pending for more than 10 minutes | Insufficient vCPU quota or zone capacity | Check the [quota](#29-check-the-vcpu-quota), use fewer machines, or try another subnet |
| A command hangs, or stops at its time limit | The connection dropped, or the computer went to sleep | Keep the computer awake. Run `uv run hpcctl status` first: the job may already be queued |
| `GLIBC_... not found` in the job log | The engine was built on a newer system than the cluster | Build on Ubuntu 24.04 |

## License

See [LICENSE](LICENSE).

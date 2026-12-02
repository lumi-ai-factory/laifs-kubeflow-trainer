package remote

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apiruntime "k8s.io/apimachinery/pkg/runtime"
	batchv1ac "k8s.io/client-go/applyconfigurations/batch/v1"
	corev1ac "k8s.io/client-go/applyconfigurations/core/v1"
	"k8s.io/utils/ptr"
	jobsetv1alpha2ac "sigs.k8s.io/jobset/client-go/applyconfiguration/jobset/v1alpha2"

	trainer "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"
	"github.com/kubeflow/trainer/v2/pkg/constants"
	"github.com/kubeflow/trainer/v2/pkg/runtime"
	"github.com/kubeflow/trainer/v2/pkg/runtime/framework"
	"github.com/kubeflow/trainer/v2/pkg/runtime/framework/plugins/jobset"
	testingutil "github.com/kubeflow/trainer/v2/pkg/util/testing"
)

// Helper to create Remote plugin instance
func getRemotePlugin(t *testing.T) *Remote {
	t.Helper()

	plugin, err := New(context.TODO(), nil, nil, nil)
	if err != nil {
		t.Fatalf("failed to create plugin: %v", err)
	}

	r, ok := plugin.(*Remote)
	if !ok {
		t.Fatalf("plugin is not *Remote")
	}

	return r
}

// Ensures Build does not crash with minimal input.
func TestBuild_DoesNotCrash(t *testing.T) {
	r := getRemotePlugin(t)

	job := &trainer.TrainJob{}

	_, err := r.Build(context.TODO(), nil, job)
	if err != nil {
		t.Fatalf("Build returned unexpected error: %v", err)
	}
}

// Ensures Build skips processing when JobSet is not present.
func TestBuild_SkipsWhenNoJobSet(t *testing.T) {
	r := getRemotePlugin(t)

	// No JobSet information in runtime.Info
	info := runtime.NewInfo()

	job := &trainer.TrainJob{
		ObjectMeta: metav1.ObjectMeta{
			Annotations: map[string]string{},
		},
		Spec: trainer.TrainJobSpec{
			RuntimeRef: trainer.RuntimeRef{
				Name: Name,
			},
			Trainer: &trainer.Trainer{
				Command: []string{"bash", "-c", "print('hello')"},
			},
		},
	}

	_, err := r.Build(context.TODO(), info, job)

	if err != nil {
		t.Fatalf("expected no error when JobSet missing, got: %v", err)
	}
}

// Ensures Build ignores jobs with non-remote runtime.
func TestBuild_IgnoresWhenWrongRuntime(t *testing.T) {
	r := getRemotePlugin(t)

	info := runtime.NewInfo(
		runtime.WithPodSet("node", nil, 1, corev1.PodSpec{}, corev1ac.PodSpec().
			WithContainers(corev1ac.Container().WithName("node")),
		),
	)

	job := &trainer.TrainJob{
		ObjectMeta: metav1.ObjectMeta{},
		Spec: trainer.TrainJobSpec{
			RuntimeRef: trainer.RuntimeRef{
				Name: "not-remote",
			},
			Trainer: &trainer.Trainer{
				Command: []string{"bash", "-c", "print('hello')"},
			},
		},
	}

	_, err := r.Build(context.TODO(), info, job)

	if err != nil {
		t.Fatalf("expected no error when runtime is not remote, got: %v", err)
	}
}

// Ensures heredoc Python extraction works correctly.
func TestExtractPythonFromHeredoc(t *testing.T) {
	input := `
read -r -d '' SCRIPT << EOM
def hello():
    print("hi")
hello()
EOM
`

	expected := `def hello():
    print("hi")
hello()`

	out, err := extractPythonFromHeredoc(input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if strings.TrimSpace(out) != strings.TrimSpace(expected) {
		t.Fatalf("unexpected output:\n%s", out)
	}
}

// Ensures raw script is returned if heredoc markers are missing.
func TestExtractPythonFromHeredoc_NoMarkers(t *testing.T) {
	input := `print("hello")`

	out, err := extractPythonFromHeredoc(input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if out != input {
		t.Fatalf("expected original input, got: %s", out)
	}
}

// Ensures Build path executes without panic when SLURM_URI is missing.
// Depending on internal logic, Build may skip instead of returning error.
func TestBuild_MissingSlurmURI_DoesNotPanic(t *testing.T) {
	r := getRemotePlugin(t)

	info := runtime.NewInfo(
		runtime.WithPodSet("node", nil, 1, corev1.PodSpec{}, corev1ac.PodSpec().
			WithContainers(corev1ac.Container().WithName("node")),
		),
	)

	job := &trainer.TrainJob{
		ObjectMeta: metav1.ObjectMeta{
			Annotations: map[string]string{}, // SLURM_URI missing
		},
		Spec: trainer.TrainJobSpec{
			RuntimeRef: trainer.RuntimeRef{
				Name: Name,
			},
			Trainer: &trainer.Trainer{
				Command: []string{
					"bash",
					"-c",
					`read -r -d '' SCRIPT << EOM
print("hi")
EOM`,
				},
			},
		},
	}

	_, err := r.Build(context.TODO(), info, job)

	// Accept both behaviors: skip or error, but must not panic.
	if err != nil {
		t.Logf("Build returned error (acceptable): %v", err)
	}
}

// Ensures the trainer container runs the remote runner whether the remote plugin
// runs before or after the JobSet plugin. The framework does not guarantee the
// order of ComponentBuilder plugins.
func TestBuild_IndependentOfJobSetPluginOrder(t *testing.T) {
	cases := map[string]struct {
		remoteFirst bool
	}{
		"remote plugin runs before the JobSet plugin": {remoteFirst: true},
		"remote plugin runs after the JobSet plugin":  {remoteFirst: false},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			ctx := context.TODO()

			info := runtime.NewInfo(
				runtime.WithTemplateSpecObjApply(jobsetv1alpha2ac.JobSetSpec().
					WithReplicatedJobs(jobsetv1alpha2ac.ReplicatedJob().
						WithName(constants.Node).
						WithTemplate(batchv1ac.JobTemplateSpec().
							WithLabels(map[string]string{constants.LabelTrainJobAncestor: constants.AncestorTrainer}).
							WithSpec(batchv1ac.JobSpec().
								WithTemplate(corev1ac.PodTemplateSpec().
									WithSpec(corev1ac.PodSpec().
										WithContainers(corev1ac.Container().
											WithName(constants.Node).
											WithImage("test:runtime")))))))),
				runtime.WithPodSet(constants.Node, ptr.To(constants.AncestorTrainer), 1, corev1.PodSpec{}, corev1ac.PodSpec().
					WithContainers(corev1ac.Container().WithName(constants.Node)),
				),
			)

			job := &trainer.TrainJob{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test-job",
					Namespace: metav1.NamespaceDefault,
					Annotations: map[string]string{
						SlurmURIAnnotation:    "https://slurm.example",
						CredentialsAnnotation: "lumi-jdoe",
					},
				},
				Spec: trainer.TrainJobSpec{
					RuntimeRef: trainer.RuntimeRef{
						Name: Name,
					},
					Trainer: &trainer.Trainer{
						Command: []string{
							"bash",
							"-c",
							`read -r -d '' SCRIPT << EOM
print("hi")
EOM`,
						},
					},
				},
			}

			c := testingutil.NewClientBuilder().Build()
			jobSetPlugin, err := jobset.New(ctx, c, nil, nil)
			if err != nil {
				t.Fatalf("failed to create JobSet plugin: %v", err)
			}
			plugins := []framework.ComponentBuilderPlugin{
				jobSetPlugin.(framework.ComponentBuilderPlugin),
				getRemotePlugin(t),
			}
			if tc.remoteFirst {
				slices.Reverse(plugins)
			}

			// Like the controller, let the JobSet plugin consolidate the runtime template before any Build.
			if err := jobSetPlugin.(framework.PreComponentBuilderPlugin).PreBuildSync(info, job); err != nil {
				t.Fatalf("JobSet PreBuildSync returned unexpected error: %v", err)
			}

			// Like the controller, inspect the objects only after all plugins have run.
			var objs []apiruntime.ApplyConfiguration
			for _, p := range plugins {
				pluginObjs, err := p.Build(ctx, info, job)
				if err != nil {
					t.Fatalf("%s Build returned unexpected error: %v", p.Name(), err)
				}
				objs = append(objs, pluginObjs...)
			}

			var gotCommand, gotArgs []string
			var gotEnvFrom []corev1ac.EnvFromSourceApplyConfiguration
			var gotScript string
			for _, obj := range objs {
				switch o := obj.(type) {
				case *jobsetv1alpha2ac.JobSetApplyConfiguration:
					for _, rJob := range o.Spec.ReplicatedJobs {
						for _, container := range rJob.Template.Spec.Template.Spec.Containers {
							if ptr.Deref(container.Name, "") == constants.Node {
								gotCommand, gotArgs = container.Command, container.Args
								gotEnvFrom = container.EnvFrom
							}
						}
					}
				case *corev1ac.ConfigMapApplyConfiguration:
					gotScript = o.Data[ScriptKey]
				}
			}

			if diff := cmp.Diff([]string{"python3", "/runner/firecrest_runner.py"}, gotCommand); len(diff) != 0 {
				t.Errorf("Unexpected trainer command (-want,+got):\n%s", diff)
			}
			if len(gotArgs) != 0 {
				t.Errorf("Unexpected trainer args: %v", gotArgs)
			}
			if diff := cmp.Diff(`print("hi")`, gotScript); len(diff) != 0 {
				t.Errorf("Unexpected script in ConfigMap (-want,+got):\n%s", diff)
			}
			wantEnvFrom := []corev1ac.EnvFromSourceApplyConfiguration{
				*corev1ac.EnvFromSource().WithSecretRef(corev1ac.SecretEnvSource().WithName("lumi-jdoe")),
			}
			if diff := cmp.Diff(wantEnvFrom, gotEnvFrom); len(diff) != 0 {
				t.Errorf("Unexpected envFrom (-want,+got):\n%s", diff)
			}
		})
	}
}

// Ensures a job only runs with the credential set it names, and never without one.
func TestCredentialsSecret(t *testing.T) {
	cases := map[string]struct {
		annotations map[string]string
		want        string
		wantErr     bool
	}{
		"user credential set":  {annotations: map[string]string{CredentialsAnnotation: "lumi-jdoe"}, want: "lumi-jdoe"},
		"robot credential set": {annotations: map[string]string{CredentialsAnnotation: "lumi-robot"}, want: "lumi-robot"},
		"surrounding spaces":   {annotations: map[string]string{CredentialsAnnotation: " lumi-robot "}, want: "lumi-robot"},
		"no annotations":       {annotations: nil, wantErr: true},
		"other Secret":         {annotations: map[string]string{CredentialsAnnotation: "mlflow-server-secret"}, wantErr: true},
		"prefix only":          {annotations: map[string]string{CredentialsAnnotation: "lumi-"}, wantErr: true},
		"empty annotation":     {annotations: map[string]string{CredentialsAnnotation: ""}, wantErr: true},
		"not a valid name":     {annotations: map[string]string{CredentialsAnnotation: "lumi-Jane.Doe@example.org"}, wantErr: true},
		"name made too long":   {annotations: map[string]string{CredentialsAnnotation: "lumi-" + strings.Repeat("a", 60)}, wantErr: true},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			job := &trainer.TrainJob{ObjectMeta: metav1.ObjectMeta{Annotations: tc.annotations}}
			got, err := credentialsSecret(job)
			if (err != nil) != tc.wantErr {
				t.Fatalf("credentialsSecret() error = %v, wantErr %v", err, tc.wantErr)
			}
			if got != tc.want {
				t.Errorf("credentialsSecret() = %q, want %q", got, tc.want)
			}
		})
	}
}

// Ensures the webhook rejects a new remote job with missing or invalid annotations,
// so the user gets the error from TrainerClient().train() right away.
func TestValidate(t *testing.T) {
	r := getRemotePlugin(t)

	credentialsField := "metadata.annotations[" + CredentialsAnnotation + "]"
	slurmField := "metadata.annotations[" + SlurmURIAnnotation + "]"
	userField := "metadata.annotations[" + UserAnnotation + "]"
	slurm := "s3://bucket/slurm_script.sh"
	user := "jdoe"

	cases := map[string]struct {
		runtime     string
		annotations map[string]string
		update      bool
		wantFields  []string
	}{
		"valid job":             {runtime: Name, annotations: map[string]string{CredentialsAnnotation: "lumi-robot", SlurmURIAnnotation: slurm, UserAnnotation: user}},
		"credentials with key":  {runtime: Name, annotations: map[string]string{CredentialsAnnotation: "credentials: lumi-robot", SlurmURIAnnotation: slurm}, wantFields: []string{credentialsField}},
		"credentials missing":   {runtime: Name, annotations: map[string]string{SlurmURIAnnotation: slurm}, wantFields: []string{credentialsField}},
		"slurm-uri missing":     {runtime: Name, annotations: map[string]string{CredentialsAnnotation: "lumi-robot", UserAnnotation: user}, wantFields: []string{slurmField}},
		"no annotations":        {runtime: Name, annotations: nil, wantFields: []string{credentialsField, slurmField}},
		"other runtime":         {runtime: "torch-distributed", annotations: nil},
		"update is not checked": {runtime: Name, annotations: nil, update: true},
		"robot without user":    {runtime: Name, annotations: map[string]string{CredentialsAnnotation: "lumi-robot", SlurmURIAnnotation: slurm}, wantFields: []string{userField}},
		"robot with blank user": {runtime: Name, annotations: map[string]string{CredentialsAnnotation: "lumi-robot", SlurmURIAnnotation: slurm, UserAnnotation: " "}, wantFields: []string{userField}},
		"own secret, no user":   {runtime: Name, annotations: map[string]string{CredentialsAnnotation: "lumi-jdoe", SlurmURIAnnotation: slurm}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			job := &trainer.TrainJob{
				ObjectMeta: metav1.ObjectMeta{Annotations: tc.annotations},
				Spec:       trainer.TrainJobSpec{RuntimeRef: trainer.RuntimeRef{Name: tc.runtime}},
			}
			var oldJob *trainer.TrainJob
			if tc.update {
				oldJob = job.DeepCopy()
			}

			_, errs := r.Validate(context.TODO(), nil, oldJob, job)

			var gotFields []string
			for _, err := range errs {
				gotFields = append(gotFields, err.Field)
			}
			if diff := cmp.Diff(tc.wantFields, gotFields); len(diff) != 0 {
				t.Errorf("Unexpected error fields (-want,+got):\n%s\nerrors: %v", diff, errs)
			}
		})
	}
}

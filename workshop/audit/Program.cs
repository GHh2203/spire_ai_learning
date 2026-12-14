using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;

// Inspect metadata without executing the mod. A passing check is not Workshop approval.
using var pe = new PEReader(File.OpenRead(args.Single()));
var md = pe.GetMetadataReader();
var violations = new SortedSet<string>();
foreach (var handle in md.MethodDefinitions)
{
    var method = md.GetMethodDefinition(handle);
    if ((method.Attributes & MethodAttributes.PinvokeImpl) != 0)
        violations.Add("Native import " + md.GetString(method.Name));
}
foreach (var handle in md.MemberReferences)
{
    var method = md.GetMemberReference(handle);
    if (method.Parent.Kind != HandleKind.TypeReference) continue;
    var owner = md.GetTypeReference((TypeReferenceHandle)method.Parent);
    string type = md.GetString(owner.Namespace) + "." + md.GetString(owner.Name);
    string name = md.GetString(method.Name);
    bool forbidden = type switch
    {
        "System.Runtime.Loader.AssemblyLoadContext" or "System.Runtime.InteropServices.NativeLibrary"
            or "System.Diagnostics.Process" or "System.Diagnostics.ProcessStartInfo"
            or "System.Reflection.Emit.DynamicMethod" or "System.Reflection.Emit.TypeBuilder"
            or "System.Reflection.Emit.AssemblyBuilder" or "MonoMod.Utils.DynamicMethodDefinition" => true,
        "System.Reflection.Assembly" or "System.AppDomain" => name.StartsWith("Load", StringComparison.Ordinal),
        _ => name is "ShellOpen" or "LoadResourcePack" or "Compile" or "LoadFromAssemblyPath"
    };
    if (forbidden) violations.Add(type + "." + name);
}
foreach (string msg in violations) Console.Error.WriteLine(msg);
if (violations.Count != 0) return 1;
Console.WriteLine("WORKSHOP_REFERENCE_CHECK_OK");
return 0;

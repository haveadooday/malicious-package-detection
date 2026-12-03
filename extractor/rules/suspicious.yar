rule Suspicious_Base64_System
{
    strings:
        $blob = /[A-Za-z0-9+\/]{40,}={0,2}/
        $system = "os.system"
    condition:
        $blob and $system
}

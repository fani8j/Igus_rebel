"""Imported FIRST by every ROS-capable test fake process (G8): exits (code 97) unless ROS_DOMAIN_ID is in the explicit allow-list of test
domains (143; never 11) and ROS_LOCALHOST_ONLY is "1".  A fake started by hand with a forgotten environment must not join the real
robot's domain or any other by accident.  Importing this module IS the check; the rules live in domain_rules.py."""
import domain_rules

domain_rules.require_test_domain()
